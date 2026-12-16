#!/usr/bin/env python3
"""Smoke Test 3: Mink inverse kinematics on the actual Menagerie Franka Panda model."""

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

import mink  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from smoke_common import peak_rss_mib, write_result  # noqa: E402

OUT_DIR = REPO_ROOT / "artifacts/task_1/mink"
COMMAND = "source scripts/env.sh && python3 scripts/smoke/smoke_03_mink_ik.py"
PANDA_XML = REPO_ROOT / "assets/external/mujoco_menagerie/franka_emika_panda/panda.xml"


def _orientation_error(rotation_current: np.ndarray, rotation_target: np.ndarray) -> float:
    relative = rotation_current.T @ rotation_target
    cosine = float(np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0))
    return float(np.arccos(cosine))


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    result = {
        "smoke_test": "smoke_03_mink_ik",
        "dependency": "Mink inverse kinematics (with MuJoCo Franka Panda)",
        "dependency_version": f"mink {metadata.version('mink')} / mujoco {metadata.version('mujoco')}",
        "command": COMMAND,
        "device_backend": "CPU",
        "expected_behavior": (
            "Solve a reachable end-effector pose target with Mink on the actual Franka Panda model; "
            "produce finite joint positions within joint limits with small measured pose error."
        ),
        "observed_behavior": "",
        "runtime_sec": None,
        "memory": {},
        "status": "FAIL",
        "errors": [],
        "evidence": ["artifacts/task_1/mink/result.json"],
        "measurements": {},
    }
    try:
        if not PANDA_XML.is_file():
            raise FileNotFoundError(
                f"Franka Panda model not found at {PANDA_XML}; run scripts/fetch_assets.sh first."
            )
        model = mujoco.MjModel.from_xml_path(str(PANDA_XML))
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, 0)
        mujoco.mj_forward(model, data)

        q_home = np.array(model.key_qpos[0][: model.nq], dtype=float)
        frame_name = "hand"  # Actual Menagerie body name; ROS TF panda_hand is mapped by the planned ROS 2 integration.
        frame_type = "body"
        position_cost = 1.0
        orientation_cost = 1.0
        position_tolerance_m = 5.0e-3
        orientation_tolerance_rad = 2.0e-2
        dt = 0.05
        damping = 1.0e-3
        max_iterations = 100
        solver = "daqp"

        configuration = mink.Configuration(model, q=q_home)
        initial_transform = configuration.get_transform_frame_to_world(frame_name, frame_type)
        target_matrix = np.array(initial_transform.as_matrix(), copy=True)
        offset_world = np.array([0.05, 0.03, -0.05])
        target_matrix[:3, 3] += offset_world
        target = mink.SE3.from_matrix(target_matrix)

        task = mink.FrameTask(
            frame_name=frame_name,
            frame_type=frame_type,
            position_cost=position_cost,
            orientation_cost=orientation_cost,
        )
        task.set_target(target)
        limits = [mink.ConfigurationLimit(model)]

        t0 = time.perf_counter()
        iterations = 0
        position_error = float("inf")
        orientation_error = float("inf")
        velocity_norms = []
        for iteration in range(max_iterations):
            velocity = mink.solve_ik(
                configuration,
                [task],
                dt,
                solver=solver,
                damping=damping,
                limits=limits,
            )
            velocity_norms.append(float(np.linalg.norm(velocity)))
            configuration.integrate_inplace(velocity, dt)
            current = configuration.get_transform_frame_to_world(frame_name, frame_type)
            current_matrix = current.as_matrix()
            position_error = float(np.linalg.norm(target_matrix[:3, 3] - current_matrix[:3, 3]))
            orientation_error = _orientation_error(current_matrix[:3, :3], target_matrix[:3, :3])
            iterations = iteration + 1
            if (
                position_error <= position_tolerance_m
                and orientation_error <= orientation_tolerance_rad
            ):
                break
        solve_sec = time.perf_counter() - t0

        final_transform = configuration.get_transform_frame_to_world(frame_name, frame_type)
        final_matrix = final_transform.as_matrix()
        q_final = np.asarray(configuration.q, dtype=float)
        arm_q = q_final[:7]
        arm_limits = model.jnt_range[:7]
        within_limits = bool(
            np.all(arm_q >= arm_limits[:, 0] - 1e-6) and np.all(arm_q <= arm_limits[:, 1] + 1e-6)
        )
        finite = bool(np.isfinite(q_final).all() and np.isfinite(final_matrix).all())
        converged = bool(
            position_error <= position_tolerance_m
            and orientation_error <= orientation_tolerance_rad
        )
        assert finite, "Mink IK returned non-finite joint configuration"
        assert within_limits, "Mink IK violated arm joint limits"
        assert converged, (
            f"IK did not converge within tolerance: pos={position_error}, ori={orientation_error}"
        )

        solve_data = {
            "model": "assets/external/mujoco_menagerie/franka_emika_panda/panda.xml",
            "frame_name": frame_name,
            "frame_type": frame_type,
            "solver": solver,
            "damping": damping,
            "dt_s": dt,
            "max_iterations": max_iterations,
            "iterations": iterations,
            "stopping_condition": (
                f"position_error <= {position_tolerance_m} m and orientation_error <= "
                f"{orientation_tolerance_rad} rad, or max_iterations reached"
            ),
            "tolerances": {
                "position_m": position_tolerance_m,
                "orientation_rad": orientation_tolerance_rad,
            },
            "initial_position_world": initial_transform.translation().tolist(),
            "target_position_world": target_matrix[:3, 3].tolist(),
            "final_position_world": final_matrix[:3, 3].tolist(),
            "world_offset_target": offset_world.tolist(),
            "position_error_m": position_error,
            "orientation_error_rad": orientation_error,
            "converged": converged,
            "within_joint_limits": within_limits,
            "finite": finite,
            "solve_runtime_sec": round(solve_sec, 6),
            "final_qpos": q_final.tolist(),
            "arm_joint_positions_rad": arm_q.tolist(),
            "arm_joint_limits_rad": arm_limits.tolist(),
            "max_velocity_step_norm": max(velocity_norms) if velocity_norms else 0.0,
            "mink_version": metadata.version("mink"),
            "mujoco_version": metadata.version("mujoco"),
        }
        (OUT_DIR / "ik_solution.json").write_text(
            json.dumps(solve_data, indent=2) + "\n", encoding="utf-8"
        )
        result["evidence"].append("artifacts/task_1/mink/ik_solution.json")
        result["measurements"] = {
            "position_error_m": position_error,
            "orientation_error_rad": orientation_error,
            "iterations": iterations,
            "solve_runtime_sec": round(solve_sec, 6),
            "within_joint_limits": within_limits,
        }
        result["memory"] = {"peak_rss_mib": peak_rss_mib()}
        result["status"] = "PASS"
        result["observed_behavior"] = (
            f"Mink IK solved an offset reachable target for frame 'hand' using solver '{solver}' in "
            f"{iterations} iterations ({solve_sec * 1000:.2f} ms): position error "
            f"{position_error * 1000:.4f} mm, orientation error {orientation_error:.6f} rad; "
            f"all arm joints within limits."
        )
    except FileNotFoundError as exc:
        result["status"] = "BLOCKED"
        result["errors"].append(str(exc))
        result["observed_behavior"] = f"BLOCKED: {exc}"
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
    return 0 if result["status"] == "PASS" else (2 if result["status"] == "BLOCKED" else 1)


if __name__ == "__main__":
    raise SystemExit(main())
