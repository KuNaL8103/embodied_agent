"""Deterministic process-isolated headless rendering tests (EGL/llvmpipe)."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/embodied_sim"))

from embodied_sim.rendering import CameraRenderer, ProcessRenderingWorker  # noqa: E402
from embodied_sim.sim_world import SimWorld  # noqa: E402

ARTIFACT_DIR = ROOT / "artifacts/simulation/rendering_process"
pytestmark = [pytest.mark.sim, pytest.mark.render]


def _make_world(scenario: str = "camera_calibration", seed: int = 1001) -> SimWorld:
    return SimWorld(
        config_dir=ROOT / "config",
        scenario_name=scenario,
        seed=seed,
        camera_rate_hz=0.0,
        camera_resolution=(320, 240),
    )


def _wait_for(predicate, timeout_s: float = 20.0, description: str = "condition") -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise TimeoutError(f"timed out waiting for {description}")


def _rss_mib(pid: int) -> float | None:
    try:
        for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return round(float(line.split()[1]) / 1024.0, 2)
    except Exception:  # noqa: BLE001
        return None
    return None


def _pid_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _child_thread_audit(pid: int) -> dict[str, object]:
    threads = []
    try:
        tids = sorted(int(name) for name in os.listdir(f"/proc/{pid}/task") if name.isdigit())
    except Exception:  # noqa: BLE001
        tids = []
    affinities: set[int] = set()
    for tid in tids:
        comm = ""
        try:
            comm = Path(f"/proc/{pid}/task/{tid}/comm").read_text(encoding="utf-8").strip()
        except Exception:  # noqa: BLE001
            pass
        affinity = []
        try:
            affinity = sorted(int(cpu) for cpu in os.sched_getaffinity(tid))
        except Exception:  # noqa: BLE001
            pass
        affinities.update(affinity)
        threads.append({"tid": tid, "comm": comm, "affinity": affinity})
    env = {}
    try:
        raw = Path(f"/proc/{pid}/environ").read_bytes()
        for item in raw.split(b"\0"):
            if b"=" in item:
                key, value = item.split(b"=", 1)
                key_text = key.decode("utf-8", "replace")
                if key_text in (
                    "LP_NUM_THREADS",
                    "OMP_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "OPENCV_FOR_THREADS_NUM",
                    "MUJOCO_GL",
                ):
                    env[key_text] = value.decode("utf-8", "replace")
    except Exception:  # noqa: BLE001
        pass
    return {
        "thread_count": len(threads),
        "thread_names": sorted({str(thread["comm"]) for thread in threads}),
        "thread_affinity_union": sorted(affinities),
        "startup_env": env,
    }


class _Heartbeat:
    def __init__(self, cpu: int | None = None) -> None:
        self.cpu = cpu
        self.gaps: list[float] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="render_test_heartbeat", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        if self.cpu is not None:
            try:
                os.sched_setaffinity(threading.get_native_id(), {int(self.cpu)})
            except Exception:  # noqa: BLE001
                pass
        period = 0.01
        last = time.monotonic()
        next_t = last + period
        while not self._stop.is_set():
            now = time.monotonic()
            gap = now - last
            last = now
            if gap >= 0.05:
                self.gaps.append(gap)
            wait = next_t - time.monotonic()
            if wait > 0:
                time.sleep(min(wait, period))
            next_t = max(next_t + period, time.monotonic())

    def stop(self) -> float:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        return max(self.gaps, default=0.0)


_CONTROL_HEARTBEAT_SCRIPT = """
import json, os, signal, sys, time
cpu = int(sys.argv[1])
ready_path = sys.argv[2]
out_path = sys.argv[3]
stop = {"flag": False}
def _stop(_signum, _frame):
    stop["flag"] = True
signal.signal(signal.SIGTERM, _stop)
signal.signal(signal.SIGINT, _stop)
try:
    os.sched_setaffinity(0, {cpu})
except Exception:
    pass
open(ready_path, "w").write("ready")
last = time.monotonic()
next_t = last + 0.01
max_gap = 0.0
events = []
samples = 0
while not stop["flag"]:
    now = time.monotonic()
    gap = now - last
    last = now
    samples += 1
    if gap > max_gap:
        max_gap = gap
    if gap >= 0.05:
        events.append(round(gap, 4))
    wait = next_t - time.monotonic()
    if wait > 0:
        time.sleep(min(wait, 0.01))
    next_t = max(next_t + 0.01, time.monotonic())
open(out_path, "w").write(
    json.dumps({"max_gap_s": round(max_gap, 6), "events": events, "samples": samples})
)
"""


def _start_control_heartbeat(cpu: int, tmp_path: Path) -> tuple[subprocess.Popen[str], Path]:
    ready = tmp_path / "control_ready.txt"
    out = tmp_path / "control_heartbeat.json"
    proc = subprocess.Popen(
        [sys.executable, "-c", _CONTROL_HEARTBEAT_SCRIPT, str(cpu), str(ready), str(out)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    deadline = time.monotonic() + 5.0
    while not ready.exists() and time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"control heartbeat exited early: {proc.stderr.read()}")
        time.sleep(0.01)
    assert ready.exists()
    return proc, out


def _stop_control_heartbeat(proc: subprocess.Popen[str], out: Path) -> float:
    proc.terminate()
    try:
        proc.wait(timeout=3.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=2.0)
    payload = json.loads(out.read_text(encoding="utf-8"))
    return float(payload["max_gap_s"])


def test_process_worker_startup_frame_equivalence_and_gil_isolation(tmp_path):
    world = _make_world()
    allowed = sorted(int(cpu) for cpu in os.sched_getaffinity(0))
    safety_cpu = allowed[0]
    render_cpus = [cpu for cpu in allowed if cpu != safety_cpu] if len(allowed) >= 2 else []
    frames = []
    worker = ProcessRenderingWorker(
        None,
        world.camera_cfg,
        world.calibration,
        frames.append,
        camera_id=world.robot_map.camera_id,
        current_generation_getter=lambda: world.reset_generation,
        xml_text=world.xml_text,
        scenario_name=world.scenario_name,
        scenario_hash=world.scenario_hash,
        render_cpus=render_cpus,
        startup_timeout_s=30.0,
        shutdown_timeout_s=5.0,
    )
    heartbeat = _Heartbeat(cpu=safety_cpu)
    control_proc, control_out = _start_control_heartbeat(safety_cpu, tmp_path)
    heartbeat.start()
    started = time.monotonic()
    saved_env = {key: os.environ.get(key) for key in ("LP_NUM_THREADS", "OMP_NUM_THREADS")}
    os.environ["LP_NUM_THREADS"] = "7"
    os.environ["OMP_NUM_THREADS"] = "7"
    try:
        worker.start()
        # The simulator environment is restored after the child has spawned;
        # the child itself must keep the documented renderer thread caps.
        assert os.environ["LP_NUM_THREADS"] == "7"
        assert os.environ["OMP_NUM_THREADS"] == "7"
    finally:
        for key, value in saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    child_pid = worker.pid
    assert child_pid is not None and child_pid != os.getpid()
    _wait_for(
        lambda: worker.stats().worker_ready or worker.stats().startup_failed, 30.0, "worker ready"
    )
    wait_s = time.monotonic() - started
    stats = worker.stats()
    assert stats.backend == "process"
    assert stats.worker_ready is True
    assert stats.worker_alive is True
    assert stats.startup_failed is False
    assert stats.startup_s is not None and stats.startup_s > 0.0
    if render_cpus:
        assert tuple(stats.affinity) == tuple(sorted(render_cpus))
        assert safety_cpu not in stats.affinity
    snapshot = world.create_render_snapshot()
    assert snapshot.camera_pose is not None
    snapshot.submitted_monotonic_s = time.monotonic()
    expected_qpos = snapshot.qpos.copy()
    expected_camera_position = snapshot.camera_pose.position_world.copy()
    expected_camera_rotation = snapshot.camera_pose.rotation_world_from_optical.copy()
    assert worker.submit(snapshot) is True
    # Mutating the caller's snapshot after submit must not affect the queued
    # immutable copy handed to the renderer process.
    snapshot.qpos[:] = 0.0
    snapshot.camera_pose.position_world[:] = 0.0
    snapshot.camera_pose.rotation_world_from_optical[:] = 0.0
    _wait_for(lambda: bool(frames), 20.0, "isolated frame")
    _wait_for(lambda: worker.stats().queue_depth == 0, 5.0, "queue drain")
    snapshot.qpos[:] = expected_qpos
    snapshot.camera_pose.position_world[:] = expected_camera_position
    snapshot.camera_pose.rotation_world_from_optical[:] = expected_camera_rotation
    parent_heartbeat_gap_s = heartbeat.stop()
    control_heartbeat_gap_s = _stop_control_heartbeat(control_proc, control_out)
    frame = frames[0]
    child_rss_mib = _rss_mib(child_pid) if child_pid is not None else None
    parent_rss_mib = _rss_mib(os.getpid())
    child_audit = _child_thread_audit(child_pid) if child_pid is not None else {}
    if render_cpus:
        expected_affinity = set(render_cpus)
        assert set(child_audit.get("thread_affinity_union", [])) <= expected_affinity
        assert not (set(child_audit.get("thread_affinity_union", [])) & {safety_cpu})
        assert child_audit.get("thread_names")
    startup_env = child_audit.get("startup_env", {})
    assert startup_env.get("MUJOCO_GL") == "egl"
    assert startup_env.get("LP_NUM_THREADS") == "2"
    assert startup_env.get("OMP_NUM_THREADS") == "1"
    assert startup_env.get("OPENBLAS_NUM_THREADS") == "1"
    assert startup_env.get("OPENCV_FOR_THREADS_NUM") == "1"

    # The renderer runs in a distinct process; construction/render must not
    # hold the simulator parent's GIL for the previously observed 0.56-1.26 s.
    # A separate control-process heartbeat pinned to the same CPU captures
    # external WSL host pauses; the parent may not gap materially beyond it.
    assert parent_heartbeat_gap_s <= control_heartbeat_gap_s + 0.25
    assert parent_heartbeat_gap_s < 0.5 or control_heartbeat_gap_s >= 0.4
    assert stats.startup_s > 0.2

    # Exact equivalence against the previous in-process renderer.
    direct = CameraRenderer(world.model, world.camera_cfg, world.calibration)
    direct_frame = direct.render(snapshot)
    direct.close()
    assert frame.snapshot_qpos is not None
    assert np.array_equal(frame.snapshot_qpos, expected_qpos)
    assert np.array_equal(frame.camera_pose.position_world, expected_camera_position)
    assert np.array_equal(frame.camera_pose.rotation_world_from_optical, expected_camera_rotation)
    assert frame.rgb.shape == (240, 320, 3)
    assert frame.rgb.dtype == np.uint8
    assert int(frame.rgb.max()) > int(frame.rgb.min())
    assert frame.depth.shape == (240, 320)
    assert frame.depth.dtype == np.float32
    assert np.isfinite(frame.depth).all()
    assert float(frame.depth.max()) <= world.calibration.max_range_m + 1e-6
    assert (frame.depth >= 0.0).all()
    assert np.array_equal(frame.rgb, direct_frame.rgb)
    assert np.array_equal(frame.depth, direct_frame.depth)
    assert frame.calibration == direct_frame.calibration == world.calibration
    assert frame.scenario_name == world.scenario_name
    assert frame.scenario_hash == world.scenario_hash
    assert frame.stamp_sim_s == direct_frame.stamp_sim_s == snapshot.stamp_sim_s
    assert frame.sim_time_s == direct_frame.sim_time_s == snapshot.sim_time_s
    assert frame.generation == snapshot.generation
    assert frame.sequence == snapshot.sequence
    assert frame.submitted_monotonic_s == snapshot.submitted_monotonic_s
    assert frame.depth_stats == direct_frame.depth_stats
    assert np.array_equal(frame.camera_pose.position_world, direct_frame.camera_pose.position_world)
    assert np.array_equal(
        frame.camera_pose.rotation_world_from_optical,
        direct_frame.camera_pose.rotation_world_from_optical,
    )
    assert np.array_equal(frame.camera_pose.position_world, snapshot.camera_pose.position_world)
    assert np.array_equal(
        frame.camera_pose.rotation_world_from_optical,
        snapshot.camera_pose.rotation_world_from_optical,
    )
    assert frame.rgb_latency_ms > 0.0
    assert frame.depth_latency_ms > 0.0
    assert frame.total_latency_ms >= frame.rgb_latency_ms
    info = frame.calibration.camera_info()
    assert info["width"] == 320 and info["height"] == 240
    assert info["frame_id"] == "camera_color_optical_frame"

    worker.close()
    _wait_for(lambda: not _pid_exists(child_pid), 2.0, "renderer process exit")
    assert worker.stats().worker_alive is False
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    measurement = {
        "backend": stats.backend,
        "child_pid": child_pid,
        "render_cpus": render_cpus,
        "child_affinity": list(stats.affinity),
        "worker_startup_s": stats.startup_s,
        "parent_wait_s": round(wait_s, 4),
        "parent_heartbeat_max_gap_s": round(parent_heartbeat_gap_s, 4),
        "control_process_heartbeat_max_gap_s": round(control_heartbeat_gap_s, 4),
        "frame_rgb_latency_ms": round(frame.rgb_latency_ms, 3),
        "frame_depth_latency_ms": round(frame.depth_latency_ms, 3),
        "frame_total_latency_ms": round(frame.total_latency_ms, 3),
        "direct_total_latency_ms": round(direct_frame.total_latency_ms, 3),
        "child_rss_mib": child_rss_mib,
        "parent_rss_mib": parent_rss_mib,
        "child_thread_audit": child_audit,
        "exact_rgb_equal": True,
        "exact_depth_equal": True,
    }
    (ARTIFACT_DIR / "measurements.json").write_text(
        json.dumps(measurement, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def test_process_worker_latest_frame_generation_and_reload_invalidation():
    world = _make_world()
    generation = {"value": 0}
    frames = []
    worker = ProcessRenderingWorker(
        None,
        world.camera_cfg,
        world.calibration,
        frames.append,
        camera_id=world.robot_map.camera_id,
        current_generation_getter=lambda: generation["value"],
        xml_text=world.xml_text,
        scenario_name=world.scenario_name,
        scenario_hash=world.scenario_hash,
    )
    worker.start()
    child_pid = worker.pid
    try:
        _wait_for(
            lambda: worker.stats().worker_ready or worker.stats().startup_failed,
            30.0,
            "worker ready",
        )
        assert worker.stats().worker_ready is True
        first = world.create_render_snapshot()
        first.sequence = 1
        assert worker.submit(first)
        _wait_for(lambda: worker.stats().busy, 5.0, "first render busy")
        second = world.create_render_snapshot()
        second.sequence = 2
        third = world.create_render_snapshot()
        third.sequence = 3
        assert worker.submit(second)
        assert worker.submit(third)
        stats = worker.stats()
        assert stats.queue_depth <= 1
        assert stats.frames_dropped_superseded >= 1
        _wait_for(lambda: len(frames) >= 2 and worker.wait_idle(0.2), 20.0, "latest frame only")
        assert [frame.sequence for frame in frames] == [1, 3]

        # Generation change invalidates both pending and in-flight frames.
        generation["value"] = 1
        worker.set_generation(1)
        stale_snapshot = world.create_render_snapshot()
        stale_snapshot.generation = 0
        stale_snapshot.sequence = 4
        assert worker.submit(stale_snapshot)
        generation["value"] = 2
        worker.set_generation(2)
        _wait_for(lambda: worker.wait_idle(0.2), 10.0, "stale generation drain")
        assert len(frames) == 2
        assert worker.stats().frames_dropped_stale_generation >= 1

        fresh_snapshot = world.create_render_snapshot()
        fresh_snapshot.generation = 2
        fresh_snapshot.sequence = 5
        assert worker.submit(fresh_snapshot)
        _wait_for(lambda: len(frames) >= 3, 20.0, "fresh generation frame")
        assert frames[-1].generation == 2
        assert frames[-1].sequence == 5

        # Model reload keeps the same renderer process/EGL lifetime while
        # rebuilding its private model/context and filtering pre-reset frames.
        next_world = _make_world("basic_pick_place", seed=1007)
        generation["value"] = 3
        worker.set_generation(3)
        assert worker.reload_model(
            next_world.xml_text,
            camera_cfg=next_world.camera_cfg,
            calibration=next_world.calibration,
            camera_id=next_world.robot_map.camera_id,
            scenario_name=next_world.scenario_name,
            scenario_hash=next_world.scenario_hash,
        )
        _wait_for(
            lambda: worker.stats().reload_count >= 1 and worker.stats().worker_ready,
            20.0,
            "reload ready",
        )
        assert worker.pid == child_pid
        assert worker.stats().last_reload_s is not None
        reload_snapshot = next_world.create_render_snapshot()
        reload_snapshot.generation = 3
        reload_snapshot.sequence = 6
        assert worker.submit(reload_snapshot)
        _wait_for(lambda: len(frames) >= 4, 20.0, "reloaded frame")
        reloaded = frames[-1]
        assert reloaded.generation == 3
        assert reloaded.sequence == 6
        assert reloaded.scenario_name == next_world.scenario_name
        assert reloaded.scenario_hash == next_world.scenario_hash
        direct = CameraRenderer(next_world.model, next_world.camera_cfg, next_world.calibration)
        direct_reloaded = direct.render(reload_snapshot)
        direct.close()
        assert np.array_equal(reloaded.rgb, direct_reloaded.rgb)
        assert np.array_equal(reloaded.depth, direct_reloaded.depth)
        assert reloaded.calibration == direct_reloaded.calibration
        assert not any(frame.scenario_hash == next_world.scenario_hash for frame in frames[:-1])
    finally:
        worker.close()
    assert child_pid is not None
    _wait_for(lambda: not _pid_exists(child_pid), 2.0, "renderer process exit")
    assert worker.stats().worker_alive is False


def test_process_worker_start_failure_and_runtime_crash_are_bounded():
    world = _make_world()
    frames = []
    bad_worker = ProcessRenderingWorker(
        None,
        world.camera_cfg,
        world.calibration,
        frames.append,
        xml_text="<mujoco><worldbody></mujoco>",
        scenario_name="invalid",
        scenario_hash="invalid",
        startup_timeout_s=15.0,
        shutdown_timeout_s=3.0,
    )
    bad_worker.start()
    _wait_for(lambda: bad_worker.stats().startup_failed, 20.0, "startup failure")
    stats = bad_worker.stats()
    assert stats.worker_alive is False
    assert stats.startup_error
    assert stats.render_failures >= 1
    assert bad_worker.submit(world.create_render_snapshot()) is False
    assert frames == []
    bad_pid = stats.process_id
    bad_worker.close()
    if bad_pid is not None:
        _wait_for(lambda: not _pid_exists(bad_pid), 2.0, "failed renderer exit")

    timeout_worker = ProcessRenderingWorker(
        None,
        world.camera_cfg,
        world.calibration,
        frames.append,
        xml_text=world.xml_text,
        scenario_name=world.scenario_name,
        scenario_hash=world.scenario_hash,
        startup_timeout_s=0.1,
        shutdown_timeout_s=2.0,
    )
    timeout_worker.start()
    timeout_pid = timeout_worker.pid
    _wait_for(lambda: timeout_worker.stats().startup_failed, 10.0, "startup timeout")
    timed_out = timeout_worker.stats()
    assert timed_out.worker_alive is False
    assert "timed out" in timed_out.startup_error.lower()
    assert timed_out.render_failures >= 1
    timeout_worker.close()
    if timeout_pid is not None:
        _wait_for(lambda: not _pid_exists(timeout_pid), 2.0, "timed-out renderer exit")

    crash_frames = []
    crash_worker = ProcessRenderingWorker(
        None,
        world.camera_cfg,
        world.calibration,
        crash_frames.append,
        current_generation_getter=lambda: 0,
        xml_text=world.xml_text,
        scenario_name=world.scenario_name,
        scenario_hash=world.scenario_hash,
        startup_timeout_s=20.0,
        shutdown_timeout_s=3.0,
    )
    crash_worker.start()
    _wait_for(lambda: crash_worker.stats().worker_ready, 25.0, "crash test worker ready")
    pid = crash_worker.pid
    assert pid is not None
    os.kill(pid, signal.SIGKILL)
    _wait_for(
        lambda: (
            crash_worker.stats().worker_alive is False and crash_worker.stats().render_failures >= 1
        ),
        10.0,
        "renderer crash detection",
    )
    crashed = crash_worker.stats()
    assert crashed.last_error
    assert crashed.last_exit_code in (-9, 137)
    assert crash_worker.submit(world.create_render_snapshot()) is False
    crash_worker.close()
    _wait_for(lambda: not _pid_exists(pid), 2.0, "crashed renderer reaped")
