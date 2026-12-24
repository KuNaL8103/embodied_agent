"""Isolated inference worker process and bounded request lifecycle client."""

from __future__ import annotations

import multiprocessing
import os
import signal
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .configuration import default_config_dir, load_perception_config
from .types import (
    COMPLETION_CANCELLED,
    COMPLETION_FAILED,
    COMPLETION_TIMEOUT,
    ObservationInfo,
    PerceptionError,
    PipelineOptions,
)

ProgressCallback = Callable[[str], None]
CancelCallback = Callable[[], bool]


def options_to_dict(options: PipelineOptions) -> dict[str, Any]:
    return {
        "mode": options.mode,
        "instruction": options.instruction,
        "request_id": options.request_id,
        "box_threshold_override": options.box_threshold_override,
        "text_threshold_override": options.text_threshold_override,
        "resource_profile": options.resource_profile,
        "return_debug_image": options.return_debug_image,
        "include_raw_candidates": options.include_raw_candidates,
        "observation_age_at_start_s": options.observation_age_at_start_s,
        "current_sim_time_s": options.current_sim_time_s,
        "current_reset_generation": options.current_reset_generation,
        "observation": None if options.observation is None else options.observation.to_dict(),
    }


def options_from_dict(payload: dict[str, Any]) -> PipelineOptions:
    obs_dict = payload.get("observation")
    observation: ObservationInfo | None = None
    if isinstance(obs_dict, dict):
        camera_info = obs_dict.get("camera_info", {})
        depth_stats = obs_dict.get("depth_stats", {})
        observation = ObservationInfo(
            observation_id=str(obs_dict.get("observation_id", "")),
            stamp_sim_s=float(obs_dict.get("stamp_sim_s", 0.0)),
            frame_id=str(obs_dict.get("frame_id", "")),
            optical_frame_id=str(obs_dict.get("optical_frame_id", "")),
            width=int(obs_dict.get("width", 0)),
            height=int(obs_dict.get("height", 0)),
            reset_generation=int(obs_dict.get("reset_generation", 0)),
            received_wall_s=float(obs_dict.get("received_wall_s", 0.0)),
            color_camera_info=dict(camera_info.get("color", {})),
            depth_camera_info=dict(camera_info.get("depth", {})),
            depth_valid_pixels=int(depth_stats.get("valid_pixels", 0)),
            depth_invalid_pixels=int(depth_stats.get("invalid_pixels", 0)),
            depth_min_m=float(depth_stats.get("min_depth_m", 0.0)),
            depth_max_m=float(depth_stats.get("max_depth_m", 0.0)),
        )
    return PipelineOptions(
        mode=str(payload.get("mode", "INVENTORY")),
        instruction=str(payload.get("instruction", "")),
        request_id=str(payload.get("request_id", "")),
        box_threshold_override=payload.get("box_threshold_override"),
        text_threshold_override=payload.get("text_threshold_override"),
        resource_profile=str(payload.get("resource_profile", "cpu_only")),
        return_debug_image=bool(payload.get("return_debug_image", False)),
        observation=observation,
        include_raw_candidates=bool(payload.get("include_raw_candidates", True)),
        observation_age_at_start_s=payload.get("observation_age_at_start_s"),
        current_sim_time_s=payload.get("current_sim_time_s"),
        current_reset_generation=payload.get("current_reset_generation"),
    )


def _failure_payload(
    *,
    request_id: str,
    completion_status: str,
    code: str,
    message: str,
    options_payload: dict[str, Any],
    stage: str = "worker",
    timing: dict[str, float] | None = None,
) -> dict[str, Any]:
    obs = options_payload.get("observation") or {}
    return {
        "request_id": request_id,
        "source_observation_id": str(obs.get("observation_id", "")),
        "stamp_sim_s": float(obs.get("stamp_sim_s", 0.0)),
        "frame_id": str(obs.get("frame_id", "")),
        "image_width": int(obs.get("width", 0)),
        "image_height": int(obs.get("height", 0)),
        "reset_generation": int(obs.get("reset_generation", 0)),
        "requested_queries": [],
        "processed_queries": [],
        "query_batches": [],
        "model_info": {},
        "detections": [],
        "stage_timings_s": dict(timing or {}),
        "resource_profile": str(options_payload.get("resource_profile", "cpu_only")),
        "device": {},
        "completion_status": completion_status,
        "success": False,
        "failure_code": code,
        "failure_message": message,
        "warnings": [],
        "errors": [{"code": code, "message": message, "stage": stage}],
        "ambiguity_infos": [],
        "raw_candidate_count": 0,
        "thresholded_candidate_count": 0,
        "suppressed_count": 0,
        "raw_candidates": [],
        "suppression_events": [],
        "segmentation_failures": [],
        "pipeline_stats": {"failed_stage": stage},
        "observation": dict(obs),
        "observation_age_at_start_s": options_payload.get("observation_age_at_start_s"),
        "observation_age_at_result_s": None,
        "inference_duration_s": 0.0,
        "scene_freshness": "UNKNOWN",
    }


def _configure_worker_process_resources(config: Any) -> dict[str, Any]:
    """Bound worker threads/affinity before PyTorch/OpenMP is imported."""
    import os

    # Keep BLAS/OpenMP libraries single-threaded; PyTorch uses its bounded
    # intra-op thread count configured by ResourceManager.
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "OPENCV_FOR_THREADS_NUM",
    ):
        os.environ.setdefault(name, "1")
    # Hugging Face tokenizers otherwise creates a Rust rayon pool sized to the
    # process affinity, adding idle/active worker threads beside PyTorch.
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    requested = max(1, int(getattr(config.worker, "cpu_threads", 1)))
    info: dict[str, Any] = {
        "requested_threads": requested,
        "tokenizers_parallelism": os.environ.get("TOKENIZERS_PARALLELISM"),
    }
    try:
        import cv2

        cv2.setNumThreads(1)
        info["opencv_threads"] = int(cv2.getNumThreads())
    except Exception:  # noqa: BLE001
        info["opencv_threads"] = None
    try:
        cpus = sorted(int(v) for v in os.sched_getaffinity(0))
    except Exception:  # noqa: BLE001
        cpus = []
    if cpus:
        # Reserve the majority of cores for simulation, control, safety
        # monitoring and scene processing when enough CPUs are available.
        worker_cpus = cpus[-requested:] if len(cpus) >= max(4, requested + 2) else cpus
        try:
            os.sched_setaffinity(0, set(worker_cpus))
            info["cpu_affinity"] = worker_cpus
        except Exception:  # noqa: BLE001
            info["cpu_affinity"] = cpus
    elif hasattr(os, "cpu_count") and os.cpu_count():
        info["cpu_affinity"] = []
    try:
        os.nice(5)
    except Exception:  # noqa: BLE001
        pass
    return info


def _worker_main(
    connection: Any,
    config_dir: str | None,
    model_root: str | None,
    profile_name: str,
    cancel_event: Any,
) -> None:
    """Child process entry point: owns the single perception pipeline instance."""

    # The parent node controls worker lifecycle through the command pipe and
    # uses SIGTERM only for bounded forced termination. Ignoring SIGINT keeps a
    # terminal/launch Ctrl-C from interrupting the child mid-inference before
    # the parent's orderly shutdown command arrives.
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    except Exception:  # noqa: BLE001
        pass
    pipeline = None
    pipeline_error: PerceptionError | None = None
    resource_manager = None
    try:
        config = load_perception_config(config_dir)
        _configure_worker_process_resources(config)
    except Exception as exc:  # noqa: BLE001
        try:
            connection.send(
                {
                    "type": "startup_error",
                    "error": {
                        "code": type(exc).__name__,
                        "message": str(exc),
                    },
                }
            )
        except Exception:  # noqa: BLE001
            pass
        connection.close()
        return
    try:
        from .perception_pipeline import PerceptionPipeline

        pipeline = PerceptionPipeline(
            config,
            model_root=model_root,
            config_dir=config_dir,
            profile_name=profile_name,
        )
        resource_manager = pipeline.resource_manager
    except PerceptionError as exc:
        pipeline_error = exc
    except Exception as exc:  # noqa: BLE001
        pipeline_error = PerceptionError(
            "WORKER_STARTUP_FAILED", f"{type(exc).__name__}: {exc}", stage="worker_startup"
        )
    try:
        connection.send(
            {
                "type": "ready",
                "pid": os.getpid(),
                "pipeline_error": (
                    None
                    if pipeline_error is None
                    else {"code": pipeline_error.code, "message": pipeline_error.message}
                ),
                "worker_mode": "process",
            }
        )
    except Exception:  # noqa: BLE001
        connection.close()
        return
    while True:
        try:
            message = connection.recv()
        except (EOFError, OSError):
            break
        if not isinstance(message, dict):
            continue
        command = message.get("cmd")
        if command == "shutdown":
            break
        if command != "run":
            continue
        request_id = str(message.get("request_id", ""))
        options_payload = dict(message.get("options", {}))
        rgb = np.asarray(message.get("rgb"))
        queries = message.get("queries")
        cancel_event.clear()  # noqa: B010
        started = time.perf_counter()
        if pipeline is None or pipeline_error is not None:
            error = pipeline_error or PerceptionError(
                "WORKER_UNAVAILABLE", "worker pipeline is unavailable", stage="worker"
            )
            payload = _failure_payload(
                request_id=request_id,
                completion_status=COMPLETION_FAILED,
                code=error.code,
                message=error.message,
                options_payload=options_payload,
                stage=error.stage,
                timing={"total_s": time.perf_counter() - started},
            )
            connection.send(
                {
                    "type": "result",
                    "request_id": request_id,
                    "worker_pid": os.getpid(),
                    "result": payload,
                }
            )
            continue

        def on_progress(
            phase: str,
            _request_id: str = request_id,
            _started: float = started,
        ) -> None:
            try:
                connection.send(
                    {
                        "type": "progress",
                        "request_id": _request_id,
                        "phase": str(phase),
                        "time_s": time.perf_counter() - _started,
                    }
                )
            except Exception:  # noqa: BLE001
                pass

        try:
            options = options_from_dict(options_payload)
            result = pipeline.run(
                rgb,
                queries=queries,
                options=options,
                progress_callback=on_progress,
                cancel_check=cancel_event.is_set,
            )
            payload = result.to_dict(include_raw=True)
            if resource_manager is not None:
                payload.setdefault("pipeline_stats", {})["worker_memory_snapshot"] = (
                    resource_manager.measure_memory_mib()
                )
            payload["worker_pid"] = os.getpid()
            payload["worker_wall_duration_s"] = float(time.perf_counter() - started)
        except Exception as exc:  # noqa: BLE001
            payload = _failure_payload(
                request_id=request_id,
                completion_status=COMPLETION_FAILED,
                code="WORKER_INFERENCE_ERROR",
                message=f"{type(exc).__name__}: {exc}",
                options_payload=options_payload,
                stage="worker",
                timing={"total_s": time.perf_counter() - started},
            )
        try:
            connection.send(
                {
                    "type": "result",
                    "request_id": request_id,
                    "worker_pid": os.getpid(),
                    "result": payload,
                }
            )
        except Exception:  # noqa: BLE001
            break
    if pipeline is not None:
        try:
            if pipeline.resource_manager.release_on_shutdown():
                pipeline.resource_manager.close()
        except Exception:  # noqa: BLE001
            pass
    try:
        connection.close()
    except Exception:  # noqa: BLE001
        pass


@dataclass
class WorkerRunOutcome:
    status: str
    result_payload: dict[str, Any] | None
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass
class WorkerStats:
    worker_start_count: int = 0
    worker_restart_count: int = 0
    worker_termination_count: int = 0
    cancellation_count: int = 0
    timeout_count: int = 0
    worker_completion_after_cancel_count: int = 0
    worker_termination_after_cancel_count: int = 0
    peak_worker_rss_mib: float = 0.0
    last_worker_termination_latency_s: float | None = None
    last_result_message: str = ""


class PerceptionWorkerClient:
    """Single-worker process manager with bounded cancellation/termination."""

    def __init__(
        self,
        *,
        config_dir: str | Path | None = None,
        model_root: str | Path | None = None,
        profile_name: str = "cpu_only",
        startup_timeout_s: float = 30.0,
        cancel_terminate_grace_s: float = 1.0,
        shutdown_timeout_s: float = 5.0,
        start_method: str = "spawn",
        worker_target: Any = None,
    ) -> None:
        self.config_dir = (
            str(Path(config_dir).resolve()) if config_dir is not None else str(default_config_dir())
        )
        self.model_root = None if model_root is None else str(Path(model_root).resolve())
        self.profile_name = str(profile_name)
        self.startup_timeout_s = float(startup_timeout_s)
        self.cancel_terminate_grace_s = float(cancel_terminate_grace_s)
        self.shutdown_timeout_s = float(shutdown_timeout_s)
        self._ctx = multiprocessing.get_context(start_method)
        self._worker_target = worker_target or _worker_main
        self._process: Any = None
        self._connection: Any = None
        self._cancel_event: Any = None
        self._stats = WorkerStats()
        self._last_pid: int | None = None
        self._idle = True

    # ------------------------------------------------------------- lifecycle
    @property
    def stats(self) -> WorkerStats:
        return self._stats

    @property
    def pid(self) -> int | None:
        return None if self._process is None else int(self._process.pid)

    def is_alive(self) -> bool:
        return bool(self._process is not None and self._process.is_alive())

    def start(self, timeout_s: float | None = None) -> dict[str, Any]:
        if self.is_alive():
            return {"ok": True, "already_started": True, "pid": self.pid}
        self._cleanup_process(terminate=False)
        parent_conn, child_conn = self._ctx.Pipe(duplex=True)
        cancel_event = self._ctx.Event()
        process = self._ctx.Process(
            target=self._worker_target,
            args=(
                child_conn,
                self.config_dir,
                self.model_root,
                self.profile_name,
                cancel_event,
            ),
            name="embodied_perception_worker",
            daemon=True,
        )
        process.start()
        child_conn.close()
        self._process = process
        self._connection = parent_conn
        self._cancel_event = cancel_event
        self._stats.worker_start_count += 1
        self._last_pid = int(process.pid) if process.pid is not None else None
        startup_timeout = self.startup_timeout_s if timeout_s is None else float(timeout_s)
        deadline = time.monotonic() + max(0.05, startup_timeout)
        while time.monotonic() < deadline:
            if parent_conn.poll(0.05):
                try:
                    message = parent_conn.recv()
                except (EOFError, OSError) as exc:
                    self._cleanup_process(terminate=True)
                    raise PerceptionError(
                        "WORKER_STARTUP_FAILED",
                        f"worker closed pipe during startup: {exc}",
                        stage="worker_startup",
                    ) from exc
                if not isinstance(message, dict):
                    continue
                if message.get("type") == "startup_error":
                    error = message.get("error", {})
                    self._cleanup_process(terminate=True)
                    raise PerceptionError(
                        "WORKER_STARTUP_FAILED",
                        f"worker startup error: {error.get('message', 'unknown')}",
                        stage="worker_startup",
                    )
                if message.get("type") == "ready":
                    self._stats.worker_restart_count += (
                        1 if self._stats.worker_start_count > 1 else 0
                    )
                    return {
                        "ok": True,
                        "pid": int(process.pid) if process.pid is not None else None,
                        "pipeline_error": message.get("pipeline_error"),
                        "startup_s": float(startup_timeout - max(0.0, deadline - time.monotonic())),
                    }
            if not process.is_alive():
                self._cleanup_process(terminate=True)
                raise PerceptionError(
                    "WORKER_STARTUP_FAILED",
                    f"worker process exited during startup with code {process.exitcode}",
                    stage="worker_startup",
                )
        self._cleanup_process(terminate=True)
        raise PerceptionError(
            "WORKER_STARTUP_TIMEOUT",
            f"worker did not become ready within {startup_timeout:.1f} s",
            stage="worker_startup",
        )

    def ensure_started(self) -> dict[str, Any]:
        if self.is_alive():
            return {"ok": True, "already_started": True, "pid": self.pid}
        return self.start()

    def _sample_rss_mib(self) -> None:
        if self._process is None:
            return
        try:
            import psutil

            process = psutil.Process(int(self._process.pid))
            rss_mib = float(process.memory_info().rss) / (1024.0 * 1024.0)
            if rss_mib > self._stats.peak_worker_rss_mib:
                self._stats.peak_worker_rss_mib = rss_mib
        except Exception:  # noqa: BLE001
            pass

    def run_request(
        self,
        *,
        request_id: str,
        rgb: np.ndarray,
        queries: list[str] | None,
        options: PipelineOptions,
        timeout_s: float,
        progress_callback: ProgressCallback | None = None,
        cancel_check: CancelCallback | None = None,
    ) -> WorkerRunOutcome:
        started = time.perf_counter()
        diagnostics: dict[str, Any] = {
            "request_id": request_id,
            "timeout_s": float(timeout_s),
            "started_wall_s": started,
            "worker_terminated": False,
            "worker_completed_after_cancel": False,
            "worker_completed_after_timeout": False,
            "cancellation_ack_s": None,
            "worker_termination_s": None,
            "worker_result_s": None,
        }
        if not self.is_alive():
            try:
                self.ensure_started()
            except PerceptionError as exc:
                payload = _failure_payload(
                    request_id=request_id,
                    completion_status=COMPLETION_FAILED,
                    code=exc.code,
                    message=exc.message,
                    options_payload=options_to_dict(options),
                    stage=exc.stage,
                    timing={"total_s": time.perf_counter() - started},
                )
                return WorkerRunOutcome("WORKER_ERROR", payload, diagnostics)
        options_payload = options_to_dict(options)
        try:
            self._cancel_event.clear()
            self._connection.send(
                {
                    "cmd": "run",
                    "request_id": request_id,
                    "rgb": np.ascontiguousarray(rgb).copy(),
                    "queries": None if queries is None else list(queries),
                    "options": options_payload,
                }
            )
        except Exception as exc:  # noqa: BLE001
            self._cleanup_process(terminate=True)
            payload = _failure_payload(
                request_id=request_id,
                completion_status=COMPLETION_FAILED,
                code="WORKER_CRASHED",
                message=f"failed to send request to worker: {type(exc).__name__}: {exc}",
                options_payload=options_payload,
                stage="worker",
                timing={"total_s": time.perf_counter() - started},
            )
            return WorkerRunOutcome("WORKER_ERROR", payload, diagnostics)

        deadline = started + max(0.05, float(timeout_s))
        stop_requested: str | None = None
        termination_deadline: float | None = None
        self._idle = False
        try:
            while True:
                now = time.monotonic()
                if stop_requested is None:
                    if cancel_check is not None and cancel_check():
                        stop_requested = "CANCELLED"
                        diagnostics["cancellation_ack_s"] = float(now - started)
                        self._stats.cancellation_count += 1
                        self._cancel_event.set()
                        termination_deadline = now + self.cancel_terminate_grace_s
                    elif now >= deadline:
                        stop_requested = "TIMEOUT"
                        diagnostics["timeout_observed_s"] = float(now - started)
                        self._stats.timeout_count += 1
                        self._cancel_event.set()
                        termination_deadline = now + self.cancel_terminate_grace_s
                if (
                    stop_requested is not None
                    and termination_deadline is not None
                    and now >= termination_deadline
                ):
                    # Grace expired: bounded termination of the isolated worker.
                    self._terminate_worker_during_request()
                    diagnostics["worker_terminated"] = True
                    diagnostics["worker_termination_s"] = float(time.perf_counter() - started)
                    if stop_requested == "CANCELLED":
                        payload = _failure_payload(
                            request_id=request_id,
                            completion_status=COMPLETION_CANCELLED,
                            code="CANCELLED",
                            message=(
                                "request cancelled; worker computation terminated after grace period"
                            ),
                            options_payload=options_payload,
                            stage="worker_cancellation",
                            timing={"total_s": time.perf_counter() - started},
                        )
                    else:
                        payload = _failure_payload(
                            request_id=request_id,
                            completion_status=COMPLETION_TIMEOUT,
                            code="INFERENCE_TIMEOUT",
                            message=(
                                "inference request timed out; worker computation terminated "
                                "after grace period"
                            ),
                            options_payload=options_payload,
                            stage="worker_timeout",
                            timing={"total_s": time.perf_counter() - started},
                        )
                    return WorkerRunOutcome(stop_requested, payload, diagnostics)
                if not self.is_alive():
                    exitcode = None if self._process is None else self._process.exitcode
                    diagnostics["worker_terminated"] = True
                    self._cleanup_process(terminate=True)
                    if stop_requested == "CANCELLED":
                        payload = _failure_payload(
                            request_id=request_id,
                            completion_status=COMPLETION_CANCELLED,
                            code="CANCELLED",
                            message="request cancelled; worker process exited during cancellation",
                            options_payload=options_payload,
                            stage="worker_cancellation",
                            timing={"total_s": time.perf_counter() - started},
                        )
                        return WorkerRunOutcome("CANCELLED", payload, diagnostics)
                    if stop_requested == "TIMEOUT":
                        payload = _failure_payload(
                            request_id=request_id,
                            completion_status=COMPLETION_TIMEOUT,
                            code="INFERENCE_TIMEOUT",
                            message="request timed out; worker process exited during timeout",
                            options_payload=options_payload,
                            stage="worker_timeout",
                            timing={"total_s": time.perf_counter() - started},
                        )
                        return WorkerRunOutcome("TIMEOUT", payload, diagnostics)
                    payload = _failure_payload(
                        request_id=request_id,
                        completion_status=COMPLETION_FAILED,
                        code="WORKER_CRASHED",
                        message=(
                            f"perception worker process exited unexpectedly with code {exitcode}"
                        ),
                        options_payload=options_payload,
                        stage="worker",
                        timing={"total_s": time.perf_counter() - started},
                    )
                    return WorkerRunOutcome("WORKER_ERROR", payload, diagnostics)
                connection = self._connection
                if connection is None:
                    break
                try:
                    has_message = connection.poll(0.02)
                except (EOFError, OSError):
                    has_message = False
                self._sample_rss_mib()
                if not has_message:
                    continue
                try:
                    message = connection.recv()
                except (EOFError, OSError) as exc:
                    self._cleanup_process(terminate=True)
                    payload = _failure_payload(
                        request_id=request_id,
                        completion_status=COMPLETION_FAILED,
                        code="WORKER_CRASHED",
                        message=f"worker pipe failed: {type(exc).__name__}: {exc}",
                        options_payload=options_payload,
                        stage="worker",
                        timing={"total_s": time.perf_counter() - started},
                    )
                    return WorkerRunOutcome("WORKER_ERROR", payload, diagnostics)
                if not isinstance(message, dict):
                    continue
                message_request_id = str(message.get("request_id", ""))
                if message_request_id != request_id:
                    # Suppress results/progress from cancelled/timed-out or
                    # stale requests; they can never become current.
                    if message.get("type") == "result":
                        self._stats.last_result_message = (
                            f"discarded stale result for request {message_request_id}"
                        )
                    continue
                if message.get("type") == "progress":
                    phase = str(message.get("phase", ""))
                    if stop_requested is None:
                        diagnostics.setdefault("phases", []).append(phase)
                        if progress_callback is not None:
                            try:
                                progress_callback(phase)
                            except Exception:  # noqa: BLE001
                                pass
                    continue
                if message.get("type") == "result":
                    diagnostics["worker_result_s"] = float(time.perf_counter() - started)
                    if stop_requested is not None:
                        if stop_requested == "CANCELLED":
                            diagnostics["worker_completed_after_cancel"] = True
                            self._stats.worker_completion_after_cancel_count += 1
                            payload = _failure_payload(
                                request_id=request_id,
                                completion_status=COMPLETION_CANCELLED,
                                code="CANCELLED",
                                message="request cancelled; late worker result discarded",
                                options_payload=options_payload,
                                stage="worker_cancellation",
                                timing={"total_s": time.perf_counter() - started},
                            )
                            return WorkerRunOutcome("CANCELLED", payload, diagnostics)
                        diagnostics["worker_completed_after_timeout"] = True
                        payload = _failure_payload(
                            request_id=request_id,
                            completion_status=COMPLETION_TIMEOUT,
                            code="INFERENCE_TIMEOUT",
                            message="request timed out; late worker result discarded",
                            options_payload=options_payload,
                            stage="worker_timeout",
                            timing={"total_s": time.perf_counter() - started},
                        )
                        return WorkerRunOutcome("TIMEOUT", payload, diagnostics)
                    result_payload = message.get("result")
                    if not isinstance(result_payload, dict):
                        result_payload = _failure_payload(
                            request_id=request_id,
                            completion_status=COMPLETION_FAILED,
                            code="INVALID_WORKER_RESULT",
                            message="worker returned a malformed result payload",
                            options_payload=options_payload,
                            stage="worker",
                            timing={"total_s": time.perf_counter() - started},
                        )
                    result_payload.setdefault("pipeline_stats", {})["worker_process_stats"] = {
                        "worker_pid": self.pid,
                        "peak_worker_rss_mib": round(self._stats.peak_worker_rss_mib, 2),
                        "worker_start_count": self._stats.worker_start_count,
                        "worker_restart_count": self._stats.worker_restart_count,
                        "worker_termination_count": self._stats.worker_termination_count,
                        "worker_mode": "process",
                    }
                    return WorkerRunOutcome("RESULT", result_payload, diagnostics)
            payload = _failure_payload(
                request_id=request_id,
                completion_status=COMPLETION_FAILED,
                code="WORKER_DISCONNECTED",
                message="worker connection closed before a result was produced",
                options_payload=options_payload,
                stage="worker",
                timing={"total_s": time.perf_counter() - started},
            )
            return WorkerRunOutcome("WORKER_ERROR", payload, diagnostics)
        finally:
            self._idle = True

    def _terminate_worker_during_request(self) -> None:
        started = time.perf_counter()
        self._cleanup_process(terminate=True)
        self._stats.worker_termination_count += 1
        self._stats.worker_termination_after_cancel_count += 1
        self._stats.last_worker_termination_latency_s = float(time.perf_counter() - started)

    def _cleanup_process(self, *, terminate: bool) -> None:
        connection = self._connection
        process = self._process
        self._connection = None
        self._process = None
        if connection is not None:
            try:
                connection.close()
            except Exception:  # noqa: BLE001
                pass
        if process is not None:
            if terminate and process.is_alive():
                try:
                    process.terminate()
                except Exception:  # noqa: BLE001
                    pass
            try:
                process.join(timeout=0.5 if not terminate else 2.0)
            except Exception:  # noqa: BLE001
                pass
            if process.is_alive():
                try:
                    if process.pid is not None:
                        os.kill(int(process.pid), signal.SIGKILL)
                except Exception:  # noqa: BLE001
                    pass
                try:
                    process.join(timeout=1.0)
                except Exception:  # noqa: BLE001
                    pass
            try:
                process.close()
            except Exception:  # noqa: BLE001
                pass

    def close(self) -> None:
        if self.is_alive() and self._connection is not None:
            try:
                self._connection.send({"cmd": "shutdown"})
            except Exception:  # noqa: BLE001
                pass
            deadline = time.monotonic() + self.shutdown_timeout_s
            while self.is_alive() and time.monotonic() < deadline:
                try:
                    if self._connection is not None and self._connection.poll(0.05):
                        try:
                            self._connection.recv()
                        except (EOFError, OSError):
                            break
                except Exception:  # noqa: BLE001
                    break
            process = self._process
            if process is not None:
                try:
                    process.join(timeout=max(0.1, deadline - time.monotonic()))
                except Exception:  # noqa: BLE001
                    pass
        self._cleanup_process(terminate=True)
        self._stats.last_result_message = "worker closed"
