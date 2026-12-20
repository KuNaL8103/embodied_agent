"""Headless RGB-D camera rendering and bounded asynchronous rendering worker."""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

# Default to headless EGL before importing MuJoCo rendering symbols.
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from .camera import CameraCalibration, CameraPoseWorld, camera_pose_from_data, process_depth
from .configuration import CameraConfig


@dataclass
class RenderSnapshot:
    qpos: np.ndarray
    qvel: np.ndarray
    sim_time_s: float
    stamp_sim_s: float
    generation: int
    sequence: int = 0
    submitted_monotonic_s: float = 0.0


@dataclass
class FrameBundle:
    rgb: np.ndarray
    depth: np.ndarray
    calibration: CameraCalibration
    camera_pose: CameraPoseWorld
    stamp_sim_s: float
    sim_time_s: float
    generation: int
    sequence: int
    rgb_latency_ms: float
    depth_latency_ms: float
    total_latency_ms: float
    depth_stats: dict[str, int | float] = field(default_factory=dict)
    snapshot_qpos: np.ndarray | None = None
    submitted_monotonic_s: float = 0.0


class CameraRenderer:
    """Synchronous RGB-D renderer using its own mirror MjData.

    The renderer must be created and used on the same thread because it owns an
    offscreen OpenGL/EGL context. It never reads or writes live simulation data.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        camera_cfg: CameraConfig,
        calibration: CameraCalibration,
        *,
        camera_id: int | None = None,
        enable_depth: bool = True,
    ) -> None:
        self.model = model
        self.camera_cfg = camera_cfg
        self.calibration = calibration
        self.camera_id = int(
            camera_id
            if camera_id is not None
            else mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_cfg.camera_name)
        )
        if self.camera_id < 0:
            raise ValueError(f"camera {camera_cfg.camera_name!r} not found in model")
        self.mirror_data = mujoco.MjData(model)
        self.renderer = mujoco.Renderer(model, height=calibration.height, width=calibration.width)
        self.enable_depth = bool(enable_depth)
        self._rng = np.random.default_rng(camera_cfg.depth_seed_offset)
        self._generation = 0
        self._closed = False

    def set_generation(self, generation: int) -> None:
        self._generation = int(generation)
        self._rng = np.random.default_rng(
            self.camera_cfg.depth_seed_offset + 1000003 * int(generation)
        )

    def close(self) -> None:
        if not self._closed:
            self.renderer.close()
            self._closed = True

    def render(self, snapshot: RenderSnapshot) -> FrameBundle:
        if self._closed:
            raise RuntimeError("camera renderer is closed")
        if snapshot.generation != self._generation:
            self.set_generation(snapshot.generation)
        self.mirror_data.qpos[:] = snapshot.qpos
        self.mirror_data.qvel[:] = snapshot.qvel
        self.mirror_data.time = snapshot.sim_time_s
        mujoco.mj_forward(self.model, self.mirror_data)
        total_start = time.perf_counter()
        self.renderer.disable_depth_rendering()
        self.renderer.update_scene(self.mirror_data, camera=self.camera_cfg.camera_name)
        rgb_start = time.perf_counter()
        rgb = np.asarray(self.renderer.render(), dtype=np.uint8).copy()
        rgb_latency_ms = (time.perf_counter() - rgb_start) * 1000.0
        if rgb.shape != (self.calibration.height, self.calibration.width, 3):
            raise RuntimeError(
                f"rendered RGB shape {rgb.shape} does not match calibration "
                f"{(self.calibration.height, self.calibration.width, 3)}"
            )
        depth_latency_ms = 0.0
        depth_stats: dict[str, int | float] = {}
        if self.enable_depth:
            self.renderer.enable_depth_rendering()
            self.renderer.update_scene(self.mirror_data, camera=self.camera_cfg.camera_name)
            depth_start = time.perf_counter()
            raw_depth = np.asarray(self.renderer.render(), dtype=np.float32).copy()
            depth_latency_ms = (time.perf_counter() - depth_start) * 1000.0
            depth, depth_stats = process_depth(
                raw_depth,
                self.calibration,
                noise_std_m=self.camera_cfg.depth_noise_std_m,
                dropout_probability=self.camera_cfg.depth_dropout_probability,
                rng=self._rng,
            )
            self.renderer.disable_depth_rendering()
        else:
            depth = np.zeros((self.calibration.height, self.calibration.width), dtype=np.float32)
        total_latency_ms = (time.perf_counter() - total_start) * 1000.0
        pose = camera_pose_from_data(self.model, self.mirror_data, self.camera_id)
        return FrameBundle(
            rgb=rgb,
            depth=depth,
            calibration=self.calibration,
            camera_pose=pose,
            stamp_sim_s=float(snapshot.stamp_sim_s),
            sim_time_s=float(snapshot.sim_time_s),
            generation=int(snapshot.generation),
            sequence=int(snapshot.sequence),
            rgb_latency_ms=float(rgb_latency_ms),
            depth_latency_ms=float(depth_latency_ms),
            total_latency_ms=float(total_latency_ms),
            depth_stats=depth_stats,
            snapshot_qpos=snapshot.qpos.copy(),
            submitted_monotonic_s=float(snapshot.submitted_monotonic_s),
        )


@dataclass
class RenderWorkerStats:
    requests_received: int = 0
    frames_rendered: int = 0
    frames_published: int = 0
    frames_dropped_superseded: int = 0
    frames_dropped_stale_generation: int = 0
    render_failures: int = 0
    last_error: str = ""
    last_rgb_latency_ms: float = 0.0
    last_depth_latency_ms: float = 0.0
    last_total_latency_ms: float = 0.0
    busy: bool = False
    pending: bool = False
    queue_depth: int = 0
    worker_alive: bool = False


class RenderingWorker:
    """Dedicated latest-frame-only RGB-D rendering worker thread.

    Rendering happens against an immutable state snapshot in a separate MuJoCo
    mirror data object with its own offscreen renderer context. The live physics
    state and actuator controls are never touched by the worker.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        camera_cfg: CameraConfig,
        calibration: CameraCalibration,
        on_frame: Callable[[FrameBundle], None] | None = None,
        *,
        camera_id: int | None = None,
        current_generation_getter: Callable[[], int] | None = None,
    ) -> None:
        self.model = model
        self.camera_cfg = camera_cfg
        self.calibration = calibration
        self.on_frame = on_frame
        self.camera_id = camera_id
        self.current_generation_getter = current_generation_getter
        self._condition = threading.Condition()
        self._pending: RenderSnapshot | None = None
        self._stop_requested = False
        self._thread: threading.Thread | None = None
        self._stats = RenderWorkerStats()
        self._generation = 0
        self._last_rendered_generation = 0
        self._idle_event = threading.Event()
        self._idle_event.set()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_requested = False
        self._thread = threading.Thread(
            target=self._run, name="embodied_sim_render_worker", daemon=True
        )
        self._thread.start()

    def submit(self, snapshot: RenderSnapshot) -> bool:
        """Submit a snapshot; replaces any unprocessed pending snapshot."""
        with self._condition:
            if self._stop_requested or self._thread is None:
                return False
            self._generation = snapshot.generation
            if self._pending is not None:
                self._stats.frames_dropped_superseded += 1
            self._pending = RenderSnapshot(
                qpos=np.asarray(snapshot.qpos, dtype=float).copy(),
                qvel=np.asarray(snapshot.qvel, dtype=float).copy(),
                sim_time_s=float(snapshot.sim_time_s),
                stamp_sim_s=float(snapshot.stamp_sim_s),
                generation=int(snapshot.generation),
                sequence=int(snapshot.sequence),
                submitted_monotonic_s=(
                    float(snapshot.submitted_monotonic_s)
                    if snapshot.submitted_monotonic_s > 0.0
                    else time.monotonic()
                ),
            )
            self._stats.requests_received += 1
            self._stats.queue_depth = 1
            self._idle_event.clear()
            self._condition.notify()
        return True

    def set_generation(self, generation: int) -> None:
        with self._condition:
            self._generation = int(generation)
            if self._pending is not None and self._pending.generation != int(generation):
                self._pending = None
                self._stats.frames_dropped_stale_generation += 1
                self._stats.queue_depth = 0
                if not self._stats.busy:
                    self._idle_event.set()

    def wait_idle(self, timeout_s: float = 5.0) -> bool:
        return self._idle_event.wait(timeout_s)

    def close(self, timeout_s: float = 5.0) -> None:
        with self._condition:
            self._stop_requested = True
            self._pending = None
            self._condition.notify_all()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=timeout_s)
            if thread.is_alive():
                raise RuntimeError("rendering worker did not stop within timeout")
        self._thread = None
        self._stats.worker_alive = False
        self._stats.busy = False
        self._stats.pending = False
        self._stats.queue_depth = 0
        self._idle_event.set()

    def stats(self) -> RenderWorkerStats:
        with self._condition:
            self._stats.busy = bool(self._stats.busy)
            self._stats.pending = self._pending is not None
            self._stats.queue_depth = 1 if self._pending is not None else 0
            self._stats.worker_alive = bool(self._thread is not None and self._thread.is_alive())
            return RenderWorkerStats(**vars(self._stats))

    def _run(self) -> None:
        renderer: CameraRenderer | None = None
        try:
            from .runtime_affinity import configure_render_thread_affinity

            configure_render_thread_affinity()

            renderer = CameraRenderer(
                self.model,
                self.camera_cfg,
                self.calibration,
                camera_id=self.camera_id,
            )
            with self._condition:
                self._stats.worker_alive = True
            while True:
                with self._condition:
                    while self._pending is None and not self._stop_requested:
                        self._stats.busy = False
                        self._stats.queue_depth = 0
                        self._idle_event.set()
                        self._condition.wait()
                    if self._stop_requested:
                        self._pending = None
                        self._stats.queue_depth = 0
                        self._stats.busy = False
                        self._idle_event.set()
                        break
                    snapshot = self._pending
                    self._pending = None
                    self._stats.busy = True
                    self._stats.queue_depth = 0
                    self._idle_event.clear()
                try:
                    frame = renderer.render(snapshot)
                    with self._condition:
                        self._stats.frames_rendered += 1
                        self._stats.last_rgb_latency_ms = frame.rgb_latency_ms
                        self._stats.last_depth_latency_ms = frame.depth_latency_ms
                        self._stats.last_total_latency_ms = frame.total_latency_ms
                        current_generation = (
                            self.current_generation_getter()
                            if self.current_generation_getter is not None
                            else self._generation
                        )
                    if frame.generation != int(current_generation):
                        with self._condition:
                            self._stats.frames_dropped_stale_generation += 1
                        continue
                    if self.on_frame is not None:
                        self.on_frame(frame)
                        with self._condition:
                            self._stats.frames_published += 1
                except Exception as exc:  # noqa: BLE001
                    with self._condition:
                        self._stats.render_failures += 1
                        self._stats.last_error = f"{type(exc).__name__}: {exc}"
        except Exception as exc:  # noqa: BLE001
            with self._condition:
                self._stats.render_failures += 1
                self._stats.last_error = f"worker startup failed: {type(exc).__name__}: {exc}"
                self._stats.worker_alive = False
        finally:
            if renderer is not None:
                try:
                    renderer.close()
                except Exception:  # noqa: BLE001
                    pass
            with self._condition:
                self._stats.busy = False
                self._stats.pending = False
                self._stats.queue_depth = 0
                self._idle_event.set()
