#!/usr/bin/env python3
"""Smoke Test 9: evaluate TOPPRA and Ruckig and validate trajectory time parameterization."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
import traceback
from importlib import metadata
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np  # noqa: E402

from smoke_common import peak_rss_mib, write_result  # noqa: E402

OUT_DIR = REPO_ROOT / "artifacts/task_1/time_parameterization"
COMMAND = "source scripts/env.sh && python3 scripts/smoke/smoke_09_time_parameterization.py"

WAYPOINTS = np.array(
    [
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.3, -0.2, 0.1, 0.0, 0.2, 0.0, 0.1],
        [0.5, -0.4, 0.2, 0.1, 0.3, 0.1, 0.2],
    ]
)
VELOCITY_LIMITS = np.full(7, 1.5)
ACCELERATION_LIMITS = np.full(7, 3.0)
PATH_SEGMENT_TIMES = np.array([0.0, 0.4, 1.0])


def _check_rollout(
    *,
    times: np.ndarray,
    positions: np.ndarray,
    velocities: np.ndarray,
    accelerations: np.ndarray,
    start: np.ndarray,
    goal: np.ndarray,
    velocity_tolerance: float,
    acceleration_tolerance: float,
) -> dict:
    timestamps_monotonic = bool(np.all(np.diff(times) > 0.0))
    finite = bool(
        np.isfinite(times).all()
        and np.isfinite(positions).all()
        and np.isfinite(velocities).all()
        and np.isfinite(accelerations).all()
    )
    endpoint_errors = {
        "start_position_max_abs": float(np.max(np.abs(positions[0] - start))),
        "end_position_max_abs": float(np.max(np.abs(positions[-1] - goal))),
    }
    max_abs_velocity = float(np.max(np.abs(velocities)))
    max_abs_acceleration = float(np.max(np.abs(accelerations)))
    velocity_ok = bool(
        max_abs_velocity <= float(np.max(VELOCITY_LIMITS)) * (1.0 + velocity_tolerance)
    )
    acceleration_ok = bool(
        max_abs_acceleration <= float(np.max(ACCELERATION_LIMITS)) * (1.0 + acceleration_tolerance)
    )
    endpoint_ok = bool(
        endpoint_errors["start_position_max_abs"] <= 1e-6
        and endpoint_errors["end_position_max_abs"] <= 1e-6
    )
    return {
        "sample_count": int(len(times)),
        "duration_sec": float(times[-1] - times[0]),
        "timestamps_monotonic_increasing": timestamps_monotonic,
        "finite_positions_velocities_accelerations": finite,
        "endpoint_consistency": endpoint_errors,
        "endpoint_consistent": endpoint_ok,
        "max_abs_velocity_rad_s": max_abs_velocity,
        "velocity_limit_rad_s": float(np.max(VELOCITY_LIMITS)),
        "velocity_within_limit": velocity_ok,
        "max_abs_acceleration_rad_s2": max_abs_acceleration,
        "acceleration_limit_rad_s2": float(np.max(ACCELERATION_LIMITS)),
        "acceleration_within_limit": acceleration_ok,
        "pass": bool(
            timestamps_monotonic and finite and endpoint_ok and velocity_ok and acceleration_ok
        ),
    }


def evaluate_toppra() -> dict:
    import toppra as ta
    import toppra.algorithm as algo
    import toppra.constraint as constraint

    version = metadata.version("toppra")
    t0 = time.perf_counter()
    try:
        path = ta.SplineInterpolator(PATH_SEGMENT_TIMES, WAYPOINTS)
        velocity_constraint = constraint.JointVelocityConstraint(
            np.column_stack([-VELOCITY_LIMITS, VELOCITY_LIMITS])
        )
        acceleration_constraint = constraint.JointAccelerationConstraint(
            np.column_stack([-ACCELERATION_LIMITS, ACCELERATION_LIMITS])
        )
        instance = algo.TOPPRA(
            [velocity_constraint, acceleration_constraint],
            path,
            solver_wrapper="seidel",
            parametrizer="ParametrizeConstAccel",
        )
        trajectory = instance.compute_trajectory(0.0, 0.0)
        solve_sec = time.perf_counter() - t0
        if trajectory is None:
            return {
                "installed": True,
                "version": version,
                "pass": False,
                "error": "TOPPRA returned None",
            }
        duration = float(trajectory.duration)
        times = np.linspace(0.0, duration, 201)
        positions = np.asarray(trajectory.eval(times), dtype=float)
        velocities = np.asarray(trajectory.evald(times), dtype=float)
        accelerations = np.asarray(trajectory.evaldd(times), dtype=float)
        # TOPPRA's discretized constraint solver can slightly overshoot smooth spline limits (~0.2%);
        # use an explicit 1% numerical tolerance and record the actual maxima.
        checks = _check_rollout(
            times=times,
            positions=positions,
            velocities=velocities,
            accelerations=accelerations,
            start=WAYPOINTS[0],
            goal=WAYPOINTS[-1],
            velocity_tolerance=0.01,
            acceleration_tolerance=0.01,
        )
        return {
            "installed": True,
            "version": version,
            "solver_wrapper": "seidel",
            "parametrizer": "ParametrizeConstAccel",
            "path": "SplineInterpolator 7-DOF 3-waypoint path",
            "solve_runtime_sec": round(solve_sec, 6),
            "numerical_tolerance_fraction": 0.01,
            "checks": checks,
            "pass": checks["pass"],
            "trajectory_sample_times_sec": times[:5].tolist(),
            "trajectory_start_goal": [positions[0].tolist(), positions[-1].tolist()],
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "installed": True,
            "version": version,
            "pass": False,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc()[-1500:],
        }


def evaluate_ruckig() -> dict:
    try:
        from ruckig import InputParameter, Result, Ruckig, Trajectory
    except Exception as exc:  # noqa: BLE001
        return {
            "installed": False,
            "version": None,
            "evaluated_compatible": False,
            "note": f"Ruckig not installed in final environment (not selected): {type(exc).__name__}",
        }
    version = metadata.version("ruckig")
    t0 = time.perf_counter()
    try:
        otg = Ruckig(7, 0.01)
        inp = InputParameter(7)
        inp.current_position = WAYPOINTS[0].tolist()
        inp.current_velocity = [0.0] * 7
        inp.current_acceleration = [0.0] * 7
        inp.target_position = WAYPOINTS[-1].tolist()
        inp.target_velocity = [0.0] * 7
        inp.target_acceleration = [0.0] * 7
        inp.max_velocity = VELOCITY_LIMITS.tolist()
        inp.max_acceleration = ACCELERATION_LIMITS.tolist()
        inp.max_jerk = [10.0] * 7
        output = Trajectory(7)
        calc_result = otg.calculate(inp, output)
        solve_sec = time.perf_counter() - t0
        duration = float(output.duration)
        if not np.isfinite(duration) or duration <= 0.0:
            return {
                "installed": True,
                "version": version,
                "calc_result": str(calc_result),
                "pass": False,
                "error": "Ruckig returned invalid duration",
            }
        times = np.linspace(0.0, duration, 201)
        positions = []
        velocities = []
        accelerations = []
        for t in times:
            pos, vel, acc = output.at_time(float(t))
            positions.append(pos)
            velocities.append(vel)
            accelerations.append(acc)
        positions_arr = np.asarray(positions, dtype=float)
        velocities_arr = np.asarray(velocities, dtype=float)
        accelerations_arr = np.asarray(accelerations, dtype=float)
        checks = _check_rollout(
            times=times,
            positions=positions_arr,
            velocities=velocities_arr,
            accelerations=accelerations_arr,
            start=WAYPOINTS[0],
            goal=WAYPOINTS[-1],
            velocity_tolerance=0.01,
            acceleration_tolerance=0.01,
        )
        return {
            "installed": True,
            "version": version,
            "calc_result": str(calc_result),
            "calc_result_enum_finished": bool(calc_result == Result.Finished),
            "solve_runtime_sec": round(solve_sec, 6),
            "checks": checks,
            "pass": checks["pass"],
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "installed": True,
            "version": version,
            "pass": False,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc()[-1500:],
        }


def investigate_franka_description() -> dict:
    """Optional investigation of compatible Franka ROS description availability for future RViz use."""
    info: dict = {
        "ros2_packages_matching_franka": [],
        "apt_policy_ros_jazzy_franka_description": None,
        "apt_search_matches": [],
        "menagerie_has_mjcf_not_urdf": True,
        "note": "Optional investigation only; missing RViz robot description does not block the current foundation.",
    }
    if shutil.which("ros2"):
        proc = subprocess.run(
            ["ros2", "pkg", "list"], capture_output=True, text=True, timeout=20, check=False
        )
        if proc.returncode == 0:
            info["ros2_packages_matching_franka"] = [
                line.strip()
                for line in proc.stdout.splitlines()
                if "franka" in line.lower() or "panda" in line.lower()
            ]
    if shutil.which("apt-cache"):
        proc = subprocess.run(
            ["apt-cache", "policy", "ros-jazzy-franka-description"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        for line in proc.stdout.splitlines():
            if "Candidate:" in line:
                info["apt_policy_ros_jazzy_franka_description"] = line.split(":", 1)[1].strip()
        proc2 = subprocess.run(
            ["apt-cache", "search", "franka"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        info["apt_search_matches"] = [line.strip() for line in proc2.stdout.splitlines()[:15]]
    return info


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    result = {
        "smoke_test": "smoke_09_time_parameterization",
        "dependency": "TOPPRA (selected) with Ruckig evaluation",
        "dependency_version": f"toppra {metadata.version('toppra')}",
        "command": COMMAND,
        "device_backend": "CPU",
        "expected_behavior": (
            "Evaluate TOPPRA and Ruckig compatibility in Python 3.12, select one suitable trajectory "
            "time-parameterization dependency, and verify monotonic timestamps, finite joint positions, "
            "endpoint consistency, and velocity/acceleration limits on a 7-DOF test path."
        ),
        "observed_behavior": "",
        "runtime_sec": None,
        "memory": {},
        "status": "FAIL",
        "errors": [],
        "evidence": ["artifacts/task_1/time_parameterization/result.json"],
        "measurements": {},
    }
    try:
        toppra_eval = evaluate_toppra()
        ruckig_eval = evaluate_ruckig()
        description_info = investigate_franka_description()
        selected = "toppra" if toppra_eval.get("pass") else None
        if selected is None and ruckig_eval.get("pass"):
            selected = "ruckig"
        details = {
            "selected_dependency": selected,
            "selection_rationale": (
                "TOPPRA 0.6.11 provides an official manylinux cp312 wheel, accepts a continuous 7-DOF "
                "spline path with joint velocity/acceleration constraints, and directly produces a "
                "time-parameterized trajectory. Ruckig 0.19.4 is also importable and generates a "
                "valid point-to-point trajectory, but is not retained as a second timing dependency."
            ),
            "test_limits": {
                "velocity_rad_s": VELOCITY_LIMITS.tolist(),
                "acceleration_rad_s2": ACCELERATION_LIMITS.tolist(),
                "waypoints": WAYPOINTS.tolist(),
            },
            "toppra_evaluation": toppra_eval,
            "ruckig_evaluation": ruckig_eval,
            "franka_robot_description_investigation": description_info,
        }
        (OUT_DIR / "time_parameterization.json").write_text(
            json.dumps(details, indent=2) + "\n", encoding="utf-8"
        )
        result["evidence"].append(
            "artifacts/task_1/time_parameterization/time_parameterization.json"
        )
        if selected != "toppra":
            raise AssertionError(
                f"TOPPRA validation did not pass (selected={selected}, toppra={toppra_eval})"
            )
        checks = toppra_eval["checks"]
        result["measurements"] = {
            "selected_dependency": selected,
            "duration_sec": checks["duration_sec"],
            "max_abs_velocity_rad_s": checks["max_abs_velocity_rad_s"],
            "max_abs_acceleration_rad_s2": checks["max_abs_acceleration_rad_s2"],
            "timestamps_monotonic_increasing": checks["timestamps_monotonic_increasing"],
            "endpoint_consistent": checks["endpoint_consistent"],
            "velocity_within_limit": checks["velocity_within_limit"],
            "acceleration_within_limit": checks["acceleration_within_limit"],
            "ruckig_installed_evaluated": ruckig_eval.get("installed", False),
            "ruckig_pass": ruckig_eval.get("pass", False),
            "franka_description_ros_packages": description_info["ros2_packages_matching_franka"],
        }
        result["memory"] = {"peak_rss_mib": peak_rss_mib()}
        result["status"] = "PASS"
        result["observed_behavior"] = (
            f"Selected TOPPRA {metadata.version('toppra')}: generated a {checks['duration_sec']:.3f} s "
            f"trajectory for the 7-DOF test path with monotonically increasing timestamps, finite "
            f"positions, consistent endpoints, max |velocity|={checks['max_abs_velocity_rad_s']:.3f} "
            f"rad/s (limit {checks['velocity_limit_rad_s']}) and max |acceleration|="
            f"{checks['max_abs_acceleration_rad_s2']:.3f} rad/s^2 (limit {checks['acceleration_limit_rad_s2']}, "
            f"1% numerical tolerance). Ruckig installed/evaluated this run: "
            f"{ruckig_eval.get('installed')} (pass={ruckig_eval.get('pass')})."
        )
    except Exception as exc:  # noqa: BLE001
        result["status"] = "FAIL"
        result["errors"].append(f"{type(exc).__name__}: {exc}")
        result["errors"].append(traceback.format_exc()[-2000:])
        result["observed_behavior"] = f"FAIL: {type(exc).__name__}: {exc}"
    finally:
        result["runtime_sec"] = round(time.perf_counter() - start, 3)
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
