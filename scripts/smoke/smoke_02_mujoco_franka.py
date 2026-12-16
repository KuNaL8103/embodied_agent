#!/usr/bin/env python3
"""Smoke Test 2: MuJoCo with the actual Menagerie Franka Panda model and RGB-D rendering."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import traceback
from importlib import metadata
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import scene_fixture  # noqa: E402
from PIL import Image  # noqa: E402

from smoke_common import peak_rss_mib, write_result  # noqa: E402

OUT_DIR = REPO_ROOT / "artifacts/task_1/sim"
COMMAND = "source scripts/env.sh && python3 scripts/smoke/smoke_02_mujoco_franka.py"


def _name(model: mujoco.MjModel, obj_type: int, index: int) -> str:
    return mujoco.mj_id2name(model, obj_type, index) or f"unnamed_{index}"


def _joint_type_name(joint_type: int) -> str:
    return {
        int(mujoco.mjtJoint.mjJNT_FREE): "free",
        int(mujoco.mjtJoint.mjJNT_BALL): "ball",
        int(mujoco.mjtJoint.mjJNT_SLIDE): "slide",
        int(mujoco.mjtJoint.mjJNT_HINGE): "hinge",
    }.get(int(joint_type), str(int(joint_type)))


def _viewer_probe(xml_path: Path) -> dict:
    script = OUT_DIR / "viewer_probe.py"
    script.write_text(
        "import os, time\n"
        "os.environ.setdefault('MUJOCO_GL', 'glfw')\n"
        "import mujoco\n"
        "from mujoco import viewer\n"
        f"model = mujoco.MjModel.from_xml_path({str(xml_path)!r})\n"
        "data = mujoco.MjData(model)\n"
        "with viewer.launch_passive(model, data) as v:\n"
        "    for _ in range(5):\n"
        "        mujoco.mj_step(model, data)\n"
        "        v.sync()\n"
        "        time.sleep(0.02)\n"
        "print('VIEWER_OK')\n",
        encoding="utf-8",
    )
    env = dict(os.environ)
    env["PYTHONNOUSERSITE"] = "1"
    try:
        proc = subprocess.run(
            [sys.executable, str(script)],
            capture_output=True,
            text=True,
            timeout=20,
            env=env,
            check=False,
        )
        ok = proc.returncode == 0 and "VIEWER_OK" in proc.stdout
        return {
            "status": "PASS" if ok else "FAIL",
            "returncode": proc.returncode,
            "stdout": proc.stdout.strip()[-1000:],
            "stderr": proc.stderr.strip()[-1000:],
            "optional": True,
            "display": os.environ.get("DISPLAY"),
        }
    except subprocess.TimeoutExpired:
        return {
            "status": "FAIL",
            "returncode": None,
            "stdout": "",
            "stderr": "interactive viewer probe timed out after 20s and was terminated",
            "optional": True,
            "display": os.environ.get("DISPLAY"),
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "FAIL",
            "returncode": None,
            "stdout": "",
            "stderr": f"{type(exc).__name__}: {exc}",
            "optional": True,
            "display": os.environ.get("DISPLAY"),
        }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    result = {
        "smoke_test": "smoke_02_mujoco_franka",
        "dependency": "MuJoCo + MuJoCo Menagerie Franka Emika Panda",
        "dependency_version": f"mujoco {metadata.version('mujoco')}",
        "command": COMMAND,
        "device_backend": f"CPU physics + offscreen rendering (MUJOCO_GL={os.environ.get('MUJOCO_GL')})",
        "expected_behavior": (
            "Load the pinned Menagerie Franka Panda model in a synthetic tabletop scene, advance "
            "~1000 physics steps with finite state, identify joints/actuators, and render genuine "
            "RGB and metric depth images offscreen."
        ),
        "observed_behavior": "",
        "runtime_sec": None,
        "memory": {},
        "status": "FAIL",
        "errors": [],
        "evidence": ["artifacts/task_1/sim/result.json"],
        "measurements": {},
    }
    try:
        model, data, xml_path = scene_fixture.load_scene(OUT_DIR)
        model_info = {
            "model_path_in_repo": "assets/external/mujoco_menagerie/franka_emika_panda/panda.xml",
            "menagerie_commit": "c78175e250ba36b0c131b8886bdce64eb77bb22a",
            "model_license": "Apache-2.0 (MuJoCo Menagerie franka_emika_panda/LICENSE)",
            "nq": int(model.nq),
            "nv": int(model.nv),
            "nu": int(model.nu),
            "nbody": int(model.nbody),
            "ncam": int(model.ncam),
            "timestep_s": float(model.opt.timestep),
            "joints": [
                {
                    "name": _name(model, mujoco.mjtObj.mjOBJ_JOINT, i),
                    "type": _joint_type_name(model.jnt_type[i]),
                    "range": [float(model.jnt_range[i, 0]), float(model.jnt_range[i, 1])]
                    if bool(model.jnt_limited[i])
                    else None,
                }
                for i in range(model.njnt)
            ],
            "actuators": [
                {
                    "name": _name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i),
                    "transmission_targets": [int(v) for v in model.actuator_trnid[i]],
                    "ctrlrange": [
                        float(model.actuator_ctrlrange[i, 0]),
                        float(model.actuator_ctrlrange[i, 1]),
                    ],
                    "forcerange": [
                        float(model.actuator_forcerange[i, 0]),
                        float(model.actuator_forcerange[i, 1]),
                    ],
                }
                for i in range(model.nu)
            ],
            "tendons": [_name(model, mujoco.mjtObj.mjOBJ_TENDON, i) for i in range(model.ntendon)],
            "keyframes": [_name(model, mujoco.mjtObj.mjOBJ_KEY, i) for i in range(model.nkey)],
            "cameras": [_name(model, mujoco.mjtObj.mjOBJ_CAMERA, i) for i in range(model.ncam)],
            "home_qpos": [float(v) for v in model.key_qpos[0]],
            "home_ctrl": [float(v) for v in model.key_ctrl[0]],
        }
        (OUT_DIR / "model_info.json").write_text(
            json.dumps(model_info, indent=2) + "\n", encoding="utf-8"
        )
        result["evidence"].append("artifacts/task_1/sim/model_info.json")

        joint_names = [j["name"] for j in model_info["joints"]]
        actuator_names = [a["name"] for a in model_info["actuators"]]
        assert all(f"joint{i}" in joint_names for i in range(1, 8)), "missing arm joints"
        assert "finger_joint1" in joint_names and "finger_joint2" in joint_names, (
            "missing gripper joints"
        )
        assert all(f"actuator{i}" in actuator_names for i in range(1, 9)), "missing actuators"
        assert "home" in model_info["keyframes"], "missing home keyframe"

        # Bounded physics test (~1000 steps at model timestep).
        scene_fixture.reset_home(model, data)
        qpos_initial = np.array(data.qpos, copy=True)
        t0 = time.perf_counter()
        steps = 1000
        for _ in range(steps):
            mujoco.mj_step(model, data)
        physics_sec = time.perf_counter() - t0
        finite_state = bool(
            np.isfinite(data.qpos).all()
            and np.isfinite(data.qvel).all()
            and np.isfinite(data.qacc).all()
        )
        time_advanced = bool(data.time > 0.99 * steps * model.opt.timestep)
        state_change = float(np.max(np.abs(data.qpos - qpos_initial)))
        assert finite_state, "non-finite simulation state after stepping"
        assert time_advanced, f"simulation time did not advance as expected: {data.time}"
        assert state_change > 0.0, "simulation state did not change at all"

        # RGB and depth rendering with measured latency.
        width, height = scene_fixture.DEFAULT_WIDTH, scene_fixture.DEFAULT_HEIGHT
        camera = scene_fixture.CAMERA_NAME
        renderer = mujoco.Renderer(model, height=height, width=width)
        try:
            renderer.update_scene(data, camera=camera)
            _ = renderer.render()  # warmup (shader compilation)
            rgb_times = []
            rgb = None
            for _ in range(10):
                t0 = time.perf_counter()
                renderer.update_scene(data, camera=camera)
                rgb = np.asarray(renderer.render()).copy()
                rgb_times.append(time.perf_counter() - t0)
            renderer.enable_depth_rendering()
            renderer.update_scene(data, camera=camera)
            _ = renderer.render()  # depth warmup
            depth_times = []
            depth = None
            for _ in range(10):
                t0 = time.perf_counter()
                renderer.update_scene(data, camera=camera)
                depth = np.asarray(renderer.render(), dtype=np.float32).copy()
                depth_times.append(time.perf_counter() - t0)
        finally:
            renderer.close()

        assert rgb is not None and depth is not None
        assert rgb.shape == (height, width, 3) and rgb.dtype == np.uint8, (
            f"bad RGB shape/dtype {rgb.shape} {rgb.dtype}"
        )
        assert depth.shape == (height, width) and depth.dtype == np.float32, (
            f"bad depth shape/dtype {depth.shape} {depth.dtype}"
        )
        assert int(rgb.max()) > int(rgb.min()), "RGB image is constant/empty"
        depth_finite = np.isfinite(depth)
        depth_positive = depth_finite & (depth > 0.0)
        assert bool(depth_positive.any()), "no positive finite depth pixels"
        assert bool(depth_finite.all()), "non-finite depth values in rendered depth image"

        # Verify colored fixture objects are visible in the render.
        r, g, b = rgb[..., 0].astype(int), rgb[..., 1].astype(int), rgb[..., 2].astype(int)
        color_pixels = {
            "red": int(((r > 150) & (g < 80) & (b < 80)).sum()),
            "blue": int(((b > 150) & (r < 80)).sum()),
            "yellow": int(((r > 180) & (g > 150) & (b < 100)).sum()),
            "green": int(((g > 120) & (r < 100) & (b < 100)).sum()),
        }
        for color, count in color_pixels.items():
            assert count > 200, (
                f"expected visible {color} fixture object, found only {count} pixels"
            )

        Image.fromarray(rgb).save(OUT_DIR / "rgb.png")
        np.save(OUT_DIR / "depth.npy", depth)
        depth_clipped = np.clip(depth, 0.0, 2.0)
        depth_u8 = (255.0 * (1.0 - depth_clipped / 2.0)).astype(np.uint8)
        Image.fromarray(depth_u8).save(OUT_DIR / "depth_vis.png")

        cam = scene_fixture.camera_info(model, data, width=width, height=height, camera=camera)
        render_metadata = {
            "mujoco_version": metadata.version("mujoco"),
            "rendering_backend_env": os.environ.get("MUJOCO_GL", "default"),
            "resolution": [width, height],
            "rgb_shape": list(rgb.shape),
            "depth_shape": list(depth.shape),
            "depth_dtype": str(depth.dtype),
            "depth_min_m": float(depth[depth_positive].min()),
            "depth_max_m": float(depth[depth_positive].max()),
            "depth_finite_pixels": int(depth_finite.sum()),
            "depth_positive_pixels": int(depth_positive.sum()),
            "rgb_mean_intensity": float(rgb.mean()),
            "color_pixel_counts": color_pixels,
            "rgb_latency_ms": {
                "avg": float(np.mean(rgb_times) * 1000.0),
                "min": float(np.min(rgb_times) * 1000.0),
                "max": float(np.max(rgb_times) * 1000.0),
                "iterations": len(rgb_times),
            },
            "depth_latency_ms": {
                "avg": float(np.mean(depth_times) * 1000.0),
                "min": float(np.min(depth_times) * 1000.0),
                "max": float(np.max(depth_times) * 1000.0),
                "iterations": len(depth_times),
            },
            "camera": cam,
        }
        (OUT_DIR / "render_metadata.json").write_text(
            json.dumps(render_metadata, indent=2) + "\n", encoding="utf-8"
        )
        result["evidence"].extend(
            [
                "artifacts/task_1/sim/rgb.png",
                "artifacts/task_1/sim/depth.npy",
                "artifacts/task_1/sim/depth_vis.png",
                "artifacts/task_1/sim/render_metadata.json",
            ]
        )

        viewer = _viewer_probe(xml_path)
        (OUT_DIR / "viewer_test.json").write_text(
            json.dumps(viewer, indent=2) + "\n", encoding="utf-8"
        )
        result["evidence"].append("artifacts/task_1/sim/viewer_test.json")
        result["measurements"]["viewer_optional"] = viewer["status"]

        result["measurements"].update(
            {
                "physics_steps": steps,
                "physics_runtime_sec": round(physics_sec, 6),
                "physics_steps_per_sec": round(steps / physics_sec, 2),
                "sim_time_after_steps_sec": float(data.time),
                "finite_state": finite_state,
                "max_abs_qpos_change": state_change,
                "rgb_render_latency_ms_avg": render_metadata["rgb_latency_ms"]["avg"],
                "depth_render_latency_ms_avg": render_metadata["depth_latency_ms"]["avg"],
                "depth_range_m": [
                    render_metadata["depth_min_m"],
                    render_metadata["depth_max_m"],
                ],
                "color_pixels": color_pixels,
                "viewer_status": viewer["status"],
            }
        )
        result["memory"] = {"peak_rss_mib": peak_rss_mib()}
        result["status"] = "PASS"
        result["observed_behavior"] = (
            f"Loaded Franka Panda Menagerie model ({model.njnt} joints, {model.nu} actuators), advanced "
            f"{steps} steps to t={data.time:.3f}s with finite state, and rendered {width}x{height} RGB "
            f"(avg {render_metadata['rgb_latency_ms']['avg']:.2f} ms) and float32 depth "
            f"(avg {render_metadata['depth_latency_ms']['avg']:.2f} ms) with visible colored objects. "
            f"Optional interactive viewer probe: {viewer['status']}."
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
