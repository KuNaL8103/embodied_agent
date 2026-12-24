"""Headless RGB-D camera rendering and bounded asynchronous rendering worker."""

from __future__ import annotations

import multiprocessing
import os
import signal
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from typing import Any

# Default to headless EGL before importing MuJoCo rendering symbols.
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from .camera import CameraCalibration, CameraPoseWorld, camera_pose_from_data, process_depth
from .configuration import CameraConfig

# Documented renderer-process thread budget (llvmpipe 2, math/vision stacks 1).
_RENDERER_ENV_CAPS = {
    "MUJOCO_GL": "egl",
    "LP_NUM_THREADS": "2",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "OPENCV_FOR_THREADS_NUM": "1",
}


@dataclass
class RenderSnapshot:
    qpos: np.ndarray
    qvel: np.ndarray
    sim_time_s: float
    stamp_sim_s: float
    generation: int
    sequence: int = 0
    submitted_monotonic_s: float = 0.0
    scenario_name: str = ""
    scenario_hash: str = ""
    camera_pose: CameraPoseWorld | None = None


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
    scenario_name: str = ""
    scenario_hash: str = ""


def _copy_camera_pose(pose: CameraPoseWorld | None) -> CameraPoseWorld | None:
    if pose is None:
        return None
    return CameraPoseWorld(
        position_world=np.array(pose.position_world, dtype=float, copy=True),
        rotation_world_from_mujoco_camera=np.array(
            pose.rotation_world_from_mujoco_camera, dtype=float, copy=True
        ),
        rotation_world_from_camera_link=np.array(
            pose.rotation_world_from_camera_link, dtype=float, copy=True
        ),
        rotation_world_from_optical=np.array(
            pose.rotation_world_from_optical, dtype=float, copy=True
        ),
        camera_link_quat_xyzw=tuple(float(v) for v in pose.camera_link_quat_xyzw),
        optical_quat_xyzw=tuple(float(v) for v in pose.optical_quat_xyzw),
        camera_link_rotation_from_optical=np.array(
            pose.camera_link_rotation_from_optical, dtype=float, copy=True
        ),
    )


def _copy_snapshot(snapshot: RenderSnapshot) -> RenderSnapshot:
    """Return a value-isolated snapshot suitable for cross-thread/process use."""

    return RenderSnapshot(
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
        scenario_name=str(snapshot.scenario_name),
        scenario_hash=str(snapshot.scenario_hash),
        camera_pose=_copy_camera_pose(snapshot.camera_pose),
    )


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
        if snapshot.camera_pose is not None:
            expected_pose = snapshot.camera_pose
            if not (
                np.allclose(
                    pose.position_world,
                    expected_pose.position_world,
                    atol=1e-6,
                    rtol=0.0,
                )
                and np.allclose(
                    pose.rotation_world_from_optical,
                    expected_pose.rotation_world_from_optical,
                    atol=1e-6,
                    rtol=0.0,
                )
            ):
                raise RuntimeError("snapshot camera pose does not match rendered model state")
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
            scenario_name=str(snapshot.scenario_name),
            scenario_hash=str(snapshot.scenario_hash),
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
    backend: str = "thread"
    process_id: int | None = None
    worker_ready: bool = False
    startup_failed: bool = False
    startup_error: str = ""
    startup_s: float | None = None
    last_reload_s: float | None = None
    reload_count: int = 0
    affinity: tuple[int, ...] = ()
    last_exit_code: int | None = None


class RenderingWorker:
    """In-process thread rendering worker retained for compatibility/unit tests.

    The validated ``sim_node`` headless CPU path uses
    :class:`ProcessRenderingWorker` by default (``simulation.rendering.backend:
    process``) because MuJoCo EGL/llvmpipe renderer construction and frame
    callbacks can otherwise hold the simulator process's Python GIL.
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
            self._pending = _copy_snapshot(snapshot)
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
        self._stats.worker_ready = False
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
                self._stats.worker_ready = True
                self._stats.backend = "thread"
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


def _enforce_renderer_affinity(render_cpus: list[int]) -> list[int]:
    """Pin all existing renderer-process threads to the allowed render CPUs."""

    if not render_cpus:
        return sorted(int(cpu) for cpu in os.sched_getaffinity(0))
    expected = sorted({int(cpu) for cpu in render_cpus})
    try:
        os.sched_setaffinity(0, set(expected))
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"failed to set renderer CPU affinity {expected}: {type(exc).__name__}: {exc}"
        ) from exc
    try:
        tids = [int(name) for name in os.listdir("/proc/self/task") if name.isdigit()]
    except Exception:
        tids = [0]
    for tid in tids:
        try:
            os.sched_setaffinity(tid, set(expected))
        except ProcessLookupError:
            continue
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"failed to pin renderer thread {tid} to {expected}: {type(exc).__name__}: {exc}"
            ) from exc
    try:
        tids = [int(name) for name in os.listdir("/proc/self/task") if name.isdigit()]
    except Exception:
        tids = [0]
    for tid in tids:
        try:
            actual = sorted(int(cpu) for cpu in os.sched_getaffinity(tid))
        except ProcessLookupError:
            continue
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"failed to inspect renderer thread {tid} affinity: {type(exc).__name__}: {exc}"
            ) from exc
        if actual != expected:
            raise RuntimeError(
                f"renderer thread {tid} affinity mismatch: expected {expected}, actual {actual}"
            )
    return sorted(int(cpu) for cpu in os.sched_getaffinity(0))


def _renderer_process_main(
    connection: Any,
    xml_text: str,
    camera_cfg: CameraConfig,
    calibration: CameraCalibration,
    camera_id: int | None,
    enable_depth: bool,
    render_cpus: list[int],
    scenario_name: str,
    scenario_hash: str,
    parent_pid: int,
) -> None:
    """Spawned renderer process entry point.

    Owns a private MuJoCo model/mirror data and EGL/llvmpipe context. It only
    receives immutable render snapshots over the parent pipe and returns frame
    bundles; it has no live simulator state and no ROS/evaluator interfaces.
    """

    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    except Exception:  # noqa: BLE001
        pass
    try:
        import ctypes

        # PR_SET_PDEATHSIG: terminate the renderer if the owning simulator
        # process dies abruptly, preventing orphaned EGL processes.
        ctypes.CDLL(None).prctl(1, int(signal.SIGTERM), 0, 0, 0)
        if int(parent_pid) > 0 and os.getppid() != int(parent_pid):
            raise RuntimeError("simulator parent process exited before renderer startup")
    except RuntimeError:
        raise
    except Exception:  # noqa: BLE001
        pass
    os.environ.update(_RENDERER_ENV_CAPS)

    renderer: CameraRenderer | None = None
    model: Any = None
    ready_sent = False
    active_hash = str(scenario_hash)
    try:
        actual_affinity = _enforce_renderer_affinity(render_cpus)
        startup_started = time.monotonic()
        model = mujoco.MjModel.from_xml_string(xml_text)
        renderer = CameraRenderer(
            model,
            camera_cfg,
            calibration,
            camera_id=camera_id,
            enable_depth=enable_depth,
        )
        # Library/Mesa background threads can outlive the initial pin; re-pin
        # every renderer thread before signalling readiness.
        actual_affinity = _enforce_renderer_affinity(render_cpus)
        startup_s = time.monotonic() - startup_started
        connection.send(("ready", os.getpid(), startup_s, actual_affinity))
        ready_sent = True
        while True:
            try:
                message = connection.recv()
            except (EOFError, OSError, ValueError):
                break
            if not isinstance(message, tuple) or not message:
                break
            kind = message[0]
            if kind == "stop":
                break
            if kind == "render":
                if len(message) < 2:
                    continue
                snapshot = message[1]
                snapshot_hash = str(getattr(snapshot, "scenario_hash", "") or "")
                if active_hash and snapshot_hash and snapshot_hash != active_hash:
                    connection.send(
                        (
                            "render_error",
                            "snapshot scenario_hash mismatch: "
                            f"expected {active_hash}, received {snapshot_hash}",
                        )
                    )
                    continue
                try:
                    frame = renderer.render(snapshot)
                except Exception as exc:  # noqa: BLE001
                    connection.send(("render_error", f"{type(exc).__name__}: {exc}"))
                    continue
                try:
                    connection.send(("frame", frame))
                except (BrokenPipeError, EOFError, OSError, ValueError):
                    break
            elif kind == "reload":
                if len(message) < 9:
                    connection.send(("reload_error", -1, "malformed reload message"))
                    break
                (
                    _kind,
                    request_id,
                    new_xml,
                    new_camera_cfg,
                    new_calibration,
                    new_camera_id,
                    new_enable_depth,
                    _new_name,
                    new_hash,
                ) = message
                reload_started = time.monotonic()
                try:
                    if renderer is not None:
                        renderer.close()
                        renderer = None
                    model = None
                    new_model = mujoco.MjModel.from_xml_string(str(new_xml))
                    new_renderer = CameraRenderer(
                        new_model,
                        new_camera_cfg,
                        new_calibration,
                        camera_id=new_camera_id,
                        enable_depth=bool(new_enable_depth),
                    )
                    model = new_model
                    renderer = new_renderer
                    active_hash = str(new_hash)
                    _enforce_renderer_affinity(render_cpus)
                    connection.send(
                        (
                            "reload_ready",
                            int(request_id),
                            time.monotonic() - reload_started,
                            sorted(int(cpu) for cpu in os.sched_getaffinity(0)),
                        )
                    )
                except Exception as exc:  # noqa: BLE001
                    try:
                        connection.send(
                            ("reload_error", int(request_id), f"{type(exc).__name__}: {exc}")
                        )
                    except Exception:  # noqa: BLE001
                        pass
                    break
            else:
                break
    except Exception as exc:  # noqa: BLE001
        if not ready_sent:
            try:
                connection.send(("startup_error", f"{type(exc).__name__}: {exc}"))
            except Exception:  # noqa: BLE001
                pass
    finally:
        if renderer is not None:
            try:
                renderer.close()
            except Exception:  # noqa: BLE001
                pass
        try:
            connection.close()
        except Exception:  # noqa: BLE001
            pass


class ProcessRenderingWorker:
    """Spawned-process, latest-frame-only RGB-D rendering worker.

    The child process owns its MuJoCo model/mirror data and EGL/llvmpipe
    context. The simulator process keeps only a bounded single pending
    snapshot and receives immutable frame bundles, so renderer construction
    and rendering cannot hold the simulator's Python GIL. Frame results are
    generation/scenario filtered in the parent before publication.
    """

    supports_model_reload = True

    def __init__(
        self,
        model: Any = None,
        camera_cfg: CameraConfig | None = None,
        calibration: CameraCalibration | None = None,
        on_frame: Callable[[FrameBundle], None] | None = None,
        *,
        camera_id: int | None = None,
        current_generation_getter: Callable[[], int] | None = None,
        xml_text: str | None = None,
        scenario_name: str = "",
        scenario_hash: str = "",
        enable_depth: bool = True,
        render_cpus: Iterable[int] | None = None,
        startup_timeout_s: float = 60.0,
        shutdown_timeout_s: float = 5.0,
        start_method: str = "spawn",
    ) -> None:
        if camera_cfg is None or calibration is None:
            raise ValueError("ProcessRenderingWorker requires camera_cfg and calibration")
        if not xml_text:
            raise ValueError("ProcessRenderingWorker requires compiled scene xml_text")
        _ = model  # live model is never sent to or accessed by the renderer process
        self._camera_cfg = camera_cfg
        self._calibration = calibration
        self._camera_id = camera_id
        self._xml_text = str(xml_text)
        self._enable_depth = bool(enable_depth)
        self._on_frame = on_frame
        self._current_generation_getter = current_generation_getter
        self._render_cpus = sorted({int(cpu) for cpu in (render_cpus or [])})
        self._startup_timeout_s = max(0.1, float(startup_timeout_s))
        self._shutdown_timeout_s = max(0.1, float(shutdown_timeout_s))
        self._start_method = str(start_method)
        self._scenario_name = str(scenario_name)
        self._active_scenario_hash = str(scenario_hash)
        self._lock = threading.RLock()
        self._condition = threading.Condition(self._lock)
        self._stats = RenderWorkerStats(
            backend="process",
            process_id=None,
            worker_ready=False,
            affinity=tuple(self._render_cpus),
        )
        self._pending: RenderSnapshot | None = None
        self._generation = 0
        self._process: Any = None
        self._conn: Any = None
        self._manager_thread: threading.Thread | None = None
        self._child_ready = False
        self._child_busy = False
        self._stop_requested = False
        self._stop_sent = False
        self._stop_deadline: float | None = None
        self._closed = False
        self._startup_started: float | None = None
        self._reload_request: dict[str, Any] | None = None
        self._reload_sent = False
        self._reload_active_id: int | None = None
        self._reload_next_id = 0
        self._idle_event = threading.Event()
        self._idle_event.set()

    @property
    def pid(self) -> int | None:
        with self._lock:
            return self._stats.process_id

    def start(self) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError("rendering worker is closed")
            if self._process is not None and self._process.is_alive():
                return
            if self._manager_thread is not None and self._manager_thread.is_alive():
                return
            self._stop_requested = False
            self._stop_sent = False
            self._stop_deadline = None
            self._child_ready = False
            self._child_busy = False
            self._startup_started = time.monotonic()
            self._stats.startup_failed = False
            self._stats.startup_error = ""
            self._stats.backend = "process"
            self._idle_event.clear()
        ctx = multiprocessing.get_context(self._start_method)
        parent_conn, child_conn = ctx.Pipe(duplex=True)
        process = ctx.Process(
            target=_renderer_process_main,
            args=(
                child_conn,
                self._xml_text,
                self._camera_cfg,
                self._calibration,
                self._camera_id,
                self._enable_depth,
                list(self._render_cpus),
                self._scenario_name,
                self._active_scenario_hash,
                os.getpid(),
            ),
            name="embodied_sim_renderer",
            daemon=True,
        )
        original_affinity: set[int] | None = None
        if self._render_cpus:
            try:
                original_affinity = set(os.sched_getaffinity(0))
                os.sched_setaffinity(0, set(self._render_cpus))
            except Exception:  # noqa: BLE001
                original_affinity = None
        original_environment = {key: os.environ.get(key) for key in _RENDERER_ENV_CAPS}
        # Set the renderer thread caps and EGL backend before the spawned
        # interpreter imports NumPy/MuJoCo/Mesa so library-level thread pools
        # are bounded from startup; restore the simulator environment after
        # the child has been created.
        os.environ.update(_RENDERER_ENV_CAPS)
        try:
            process.start()
        except Exception:
            try:
                parent_conn.close()
            except Exception:  # noqa: BLE001
                pass
            try:
                child_conn.close()
            except Exception:  # noqa: BLE001
                pass
            raise
        finally:
            for key, value in original_environment.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
            if original_affinity is not None:
                try:
                    os.sched_setaffinity(0, original_affinity)
                except Exception:  # noqa: BLE001
                    pass
        try:
            child_conn.close()
        except Exception:  # noqa: BLE001
            pass
        manager = threading.Thread(
            target=self._manager_loop,
            name="embodied_sim_render_manager",
            daemon=True,
        )
        with self._lock:
            self._process = process
            self._conn = parent_conn
            self._manager_thread = manager
            self._stats.process_id = int(process.pid) if process.pid is not None else None
            self._stats.worker_alive = False
            self._stats.worker_ready = False
        manager.start()

    def submit(self, snapshot: RenderSnapshot) -> bool:
        """Submit a snapshot; replaces any unprocessed pending snapshot."""

        with self._lock:
            if self._stop_requested or self._closed:
                return False
            process = self._process
            if process is None or not process.is_alive():
                return False
            if self._stats.startup_failed:
                return False
            submitted = _copy_snapshot(snapshot)
            if self._pending is not None:
                self._stats.frames_dropped_superseded += 1
            self._pending = submitted
            self._stats.requests_received += 1
            self._stats.pending = True
            self._stats.queue_depth = 1
            self._idle_event.clear()
            self._condition.notify_all()
        return True

    def set_generation(self, generation: int) -> None:
        with self._lock:
            self._generation = int(generation)
            if self._pending is not None and int(self._pending.generation) != int(generation):
                self._pending = None
                self._stats.frames_dropped_stale_generation += 1
                self._stats.pending = False
                self._stats.queue_depth = 0
                if not self._child_busy and not self._reload_sent and self._reload_request is None:
                    self._idle_event.set()
            self._condition.notify_all()

    def reload_model(
        self,
        xml_text: str,
        *,
        camera_cfg: CameraConfig | None = None,
        calibration: CameraCalibration | None = None,
        camera_id: int | None = None,
        scenario_name: str = "",
        scenario_hash: str = "",
        enable_depth: bool | None = None,
    ) -> bool:
        """Request in-process model/context reload in the existing renderer process."""

        with self._lock:
            if (
                self._closed
                or self._stop_requested
                or self._stats.startup_failed
                or self._process is None
                or not self._process.is_alive()
            ):
                return False
            if camera_cfg is not None:
                self._camera_cfg = camera_cfg
            if calibration is not None:
                self._calibration = calibration
            if camera_id is not None:
                self._camera_id = camera_id
            if enable_depth is not None:
                self._enable_depth = bool(enable_depth)
            self._xml_text = str(xml_text)
            self._scenario_name = str(scenario_name)
            self._reload_next_id += 1
            request = {
                "id": int(self._reload_next_id),
                "xml_text": str(xml_text),
                "camera_cfg": self._camera_cfg,
                "calibration": self._calibration,
                "camera_id": self._camera_id,
                "enable_depth": bool(self._enable_depth),
                "scenario_name": str(scenario_name),
                "scenario_hash": str(scenario_hash),
            }
            if self._pending is not None:
                self._pending = None
                self._stats.frames_dropped_stale_generation += 1
            self._stats.pending = False
            self._stats.queue_depth = 0
            self._reload_request = request
            self._idle_event.clear()
            self._condition.notify_all()
        return True

    def wait_idle(self, timeout_s: float = 5.0) -> bool:
        return self._idle_event.wait(float(timeout_s))

    def close(self, timeout_s: float | None = None) -> None:
        timeout = max(
            0.1,
            float(self._shutdown_timeout_s if timeout_s is None else timeout_s),
        )
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._stop_requested = True
            self._pending = None
            self._reload_request = None
            self._stats.pending = False
            self._stats.queue_depth = 0
            self._stop_deadline = time.monotonic() + timeout
            self._idle_event.set()
            self._condition.notify_all()
        manager = self._manager_thread
        if manager is not None and manager.is_alive() and manager is not threading.current_thread():
            manager.join(timeout=timeout + 0.5)
        process = self._process
        if process is not None:
            if process.is_alive():
                process.join(timeout=0.5)
            if process.is_alive():
                try:
                    process.terminate()
                except Exception:  # noqa: BLE001
                    pass
                process.join(timeout=1.0)
            if process.is_alive():
                try:
                    process.kill()
                except Exception:  # noqa: BLE001
                    pass
                process.join(timeout=1.0)
        if manager is not None and manager.is_alive() and manager is not threading.current_thread():
            manager.join(timeout=0.5)
        conn = self._conn
        self._conn = None
        if conn is not None:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass
        still_alive = bool(process is not None and process.is_alive())
        with self._lock:
            self._child_ready = False
            self._child_busy = False
            self._reload_sent = False
            self._stop_deadline = None
            self._stats.worker_alive = False
            self._stats.worker_ready = False
            self._stats.busy = False
            self._stats.pending = False
            self._stats.queue_depth = 0
            self._idle_event.set()
        if still_alive:
            raise RuntimeError("rendering process did not stop within timeout")

    def stats(self) -> RenderWorkerStats:
        with self._lock:
            process = self._process
            process_alive = bool(process is not None and process.is_alive())
            alive = bool(
                process_alive
                and self._child_ready
                and not self._stop_requested
                and not self._stats.startup_failed
            )
            self._stats.worker_alive = alive
            self._stats.worker_ready = bool(
                alive and not self._reload_sent and self._reload_request is None
            )
            self._stats.busy = bool(self._child_busy or self._reload_sent)
            self._stats.pending = self._pending is not None
            self._stats.queue_depth = 1 if self._pending is not None else 0
            return replace(self._stats)

    def _current_generation(self) -> int:
        getter = self._current_generation_getter
        if getter is not None:
            try:
                return int(getter())
            except Exception:  # noqa: BLE001
                pass
        with self._lock:
            return int(self._generation)

    def _safe_send(self, message: tuple[Any, ...]) -> bool:
        conn = self._conn
        if conn is None:
            return False
        try:
            conn.send(message)
            return True
        except Exception:  # noqa: BLE001
            return False

    def _record_failure(
        self,
        message: str,
        *,
        startup: bool = False,
        exit_code: int | None = None,
    ) -> None:
        with self._lock:
            self._stats.render_failures += 1
            self._stats.last_error = message
            if startup:
                self._stats.startup_failed = True
                self._stats.startup_error = message
            if exit_code is not None:
                self._stats.last_exit_code = int(exit_code)
            self._stats.worker_alive = False
            self._stats.worker_ready = False
            self._stats.busy = False
            self._stats.pending = False
            self._stats.queue_depth = 0
            self._child_ready = False
            self._child_busy = False
            self._pending = None
            self._reload_request = None
            self._reload_sent = False
            self._reload_active_id = None
            self._idle_event.set()

    def _handle_message(self, message: Any) -> bool:
        if not isinstance(message, tuple) or not message:
            return True
        kind = message[0]
        if kind == "ready":
            try:
                pid = int(message[1])
                startup_s = float(message[2])
                affinity = tuple(int(cpu) for cpu in message[3])
            except Exception:  # noqa: BLE001
                self._record_failure("worker ready message malformed", startup=True)
                return False
            with self._lock:
                self._stats.process_id = pid
                self._stats.startup_s = startup_s
                self._stats.affinity = affinity
                self._stats.worker_ready = True
                self._stats.worker_alive = True
                self._stats.startup_failed = False
                self._stats.startup_error = ""
                self._stats.backend = "process"
                self._child_ready = True
            return True
        if kind == "startup_error":
            error = str(message[1]) if len(message) > 1 else "unknown startup error"
            self._record_failure(f"worker startup failed: {error}", startup=True)
            return False
        if kind == "frame":
            if len(message) < 2:
                return True
            frame = message[1]
            with self._lock:
                self._child_busy = False
                self._stats.frames_rendered += 1
                self._stats.last_rgb_latency_ms = float(getattr(frame, "rgb_latency_ms", 0.0))
                self._stats.last_depth_latency_ms = float(getattr(frame, "depth_latency_ms", 0.0))
                self._stats.last_total_latency_ms = float(getattr(frame, "total_latency_ms", 0.0))
                reload_pending = self._reload_request is not None or self._reload_sent
                stop_requested = self._stop_requested
            stale = False
            if stop_requested or reload_pending:
                stale = True
            elif int(frame.generation) != self._current_generation():
                stale = True
            elif (
                self._active_scenario_hash
                and getattr(frame, "scenario_hash", "")
                and str(frame.scenario_hash) != self._active_scenario_hash
            ):
                stale = True
            if stale:
                with self._lock:
                    self._stats.frames_dropped_stale_generation += 1
                return True
            if self._on_frame is not None:
                try:
                    self._on_frame(frame)
                except Exception as exc:  # noqa: BLE001
                    with self._lock:
                        self._stats.render_failures += 1
                        self._stats.last_error = (
                            f"frame callback failed: {type(exc).__name__}: {exc}"
                        )
                    return True
            with self._lock:
                self._stats.frames_published += 1
            return True
        if kind == "render_error":
            error = str(message[1]) if len(message) > 1 else "unknown render error"
            with self._lock:
                self._child_busy = False
                self._stats.render_failures += 1
                self._stats.last_error = f"render failed: {error}"
            return True
        if kind == "reload_ready":
            try:
                request_id = int(message[1])
                reload_s = float(message[2])
                affinity = tuple(int(cpu) for cpu in message[3])
            except Exception:  # noqa: BLE001
                self._record_failure("worker reload_ready message malformed", startup=True)
                return False
            with self._lock:
                self._reload_sent = False
                self._reload_active_id = None
                if (
                    self._reload_request is not None
                    and int(self._reload_request.get("id", -1)) == request_id
                ):
                    self._reload_request = None
                self._stats.last_reload_s = reload_s
                self._stats.reload_count += 1
                self._stats.affinity = affinity
                self._stats.worker_alive = True
                self._stats.worker_ready = self._reload_request is None
                self._stats.busy = False
            return True
        if kind == "reload_error":
            error = str(message[2]) if len(message) > 2 else "unknown reload error"
            self._record_failure(f"renderer reload failed: {error}", startup=True)
            return False
        return True

    def _handle_child_exit(self, process: Any, reason: str | None = None) -> None:
        exit_code = None
        if process is not None:
            try:
                # A pipe EOF can be observed just before multiprocessing reaps
                # the child; a short bounded join captures its diagnostic exit
                # code without blocking the manager indefinitely.
                process.join(timeout=0.1)
                exit_code = process.exitcode
            except Exception:  # noqa: BLE001
                exit_code = None
        with self._lock:
            already_failed = bool(self._stats.startup_failed)
            stop_requested = self._stop_requested
            was_ready = self._child_ready
            pending = self._pending is not None
        if not stop_requested and not already_failed:
            detail = reason or f"exit code {exit_code}"
            message = f"renderer process exited unexpectedly ({detail})"
            self._record_failure(
                message,
                startup=not was_ready or pending,
                exit_code=exit_code,
            )
        else:
            with self._lock:
                if exit_code is not None:
                    self._stats.last_exit_code = int(exit_code)
                self._stats.worker_alive = False
                self._stats.worker_ready = False
                self._stats.busy = False
                self._stats.pending = False
                self._stats.queue_depth = 0
                self._child_ready = False
                self._child_busy = False
                self._idle_event.set()

    def _manager_loop(self) -> None:
        process = self._process
        conn = self._conn
        if self._render_cpus:
            try:
                os.sched_setaffinity(threading.get_native_id(), set(self._render_cpus))
            except Exception:  # noqa: BLE001
                pass
        try:
            while True:
                now = time.monotonic()
                with self._lock:
                    stop_requested = self._stop_requested
                    stop_deadline = self._stop_deadline
                    stop_sent = self._stop_sent
                if stop_deadline is not None and now >= stop_deadline:
                    break
                if stop_requested and not stop_sent:
                    with self._lock:
                        self._stop_sent = True
                    if not self._safe_send(("stop",)):
                        pass
                polled = False
                if conn is not None:
                    try:
                        polled = bool(conn.poll(0.01))
                    except Exception:  # noqa: BLE001
                        polled = False
                if polled:
                    try:
                        message = conn.recv()
                    except (EOFError, OSError, ValueError) as exc:
                        self._handle_child_exit(process, reason=f"pipe closed: {exc}")
                        break
                    if not self._handle_message(message):
                        break
                    continue
                if process is None or not process.is_alive():
                    self._handle_child_exit(process)
                    break
                now = time.monotonic()
                timeout_failure = False
                with self._lock:
                    if self._stop_requested:
                        continue
                    if not self._child_ready:
                        if (
                            self._startup_started is not None
                            and now - self._startup_started > self._startup_timeout_s
                        ):
                            timeout_failure = True
                if timeout_failure:
                    self._record_failure(
                        f"worker startup timed out after {self._startup_timeout_s:.1f} s",
                        startup=True,
                    )
                    try:
                        process.terminate()
                    except Exception:  # noqa: BLE001
                        pass
                    break
                with self._lock:
                    if not self._child_ready or self._stop_requested:
                        continue
                    send_message: tuple[Any, ...] | None = None
                    if not self._child_busy:
                        if self._reload_request is not None and not self._reload_sent:
                            request = dict(self._reload_request)
                            self._reload_sent = True
                            self._reload_active_id = int(request["id"])
                            self._active_scenario_hash = str(request["scenario_hash"])
                            self._stats.busy = True
                            self._idle_event.clear()
                            send_message = (
                                "reload",
                                int(request["id"]),
                                str(request["xml_text"]),
                                request["camera_cfg"],
                                request["calibration"],
                                request["camera_id"],
                                bool(request["enable_depth"]),
                                str(request["scenario_name"]),
                                str(request["scenario_hash"]),
                            )
                        elif self._reload_request is None and self._pending is not None:
                            snapshot = self._pending
                            self._pending = None
                            self._child_busy = True
                            self._stats.pending = False
                            self._stats.queue_depth = 0
                            self._stats.busy = True
                            self._idle_event.clear()
                            send_message = ("render", snapshot)
                if send_message is not None:
                    if not self._safe_send(send_message):
                        self._handle_child_exit(process, reason="renderer command pipe closed")
                        break
                with self._lock:
                    idle = bool(
                        self._child_ready
                        and not self._child_busy
                        and self._pending is None
                        and self._reload_request is None
                        and not self._stop_requested
                    )
                    if idle:
                        self._idle_event.set()
        except Exception as exc:  # noqa: BLE001
            self._record_failure(f"render manager error: {type(exc).__name__}: {exc}")
        finally:
            with self._lock:
                self._stats.worker_alive = False
                self._stats.worker_ready = False
                self._stats.busy = False
                self._stats.pending = False
                self._stats.queue_depth = 0
                self._pending = None
                self._reload_request = None
                self._child_busy = False
                self._child_ready = False
                self._idle_event.set()
            if process is not None:
                try:
                    if not process.is_alive():
                        process.join(timeout=0.1)
                except Exception:  # noqa: BLE001
                    pass
