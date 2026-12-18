"""Unit tests for isolated worker lifecycle, cancellation, timeout, and crashes."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pytest

from embodied_perception.inference_worker import PerceptionWorkerClient
from embodied_perception.types import ObservationInfo, PerceptionError, PipelineOptions

pytestmark = pytest.mark.unit


def fake_worker_target(
    connection: Any,
    config_dir: str | None,
    model_root: str | None,
    profile_name: str,
    cancel_event: Any,
) -> None:
    del config_dir, model_root, profile_name
    connection.send({"type": "ready", "pid": 1, "pipeline_error": None, "worker_mode": "process"})
    while True:
        try:
            message = connection.recv()
        except (EOFError, OSError):
            break
        if message.get("cmd") == "shutdown":
            break
        if message.get("cmd") != "run":
            continue
        request_id = message["request_id"]
        options = message.get("options", {})
        instruction = options.get("instruction", "normal")
        connection.send({"type": "progress", "request_id": "stale-other", "phase": "DETECTING"})
        connection.send({"type": "progress", "request_id": request_id, "phase": "DETECTING"})
        if instruction == "normal":
            payload = {
                "request_id": request_id,
                "completion_status": "SUCCESS",
                "success": True,
                "detections": [],
            }
            connection.send({"type": "result", "request_id": request_id, "result": payload})
        elif instruction == "late_result_after_cancel":
            deadline = time.monotonic() + 2.0
            while not cancel_event.is_set() and time.monotonic() < deadline:
                time.sleep(0.01)
            time.sleep(0.03)
            connection.send(
                {
                    "type": "result",
                    "request_id": request_id,
                    "result": {
                        "request_id": request_id,
                        "completion_status": "SUCCESS",
                        "success": True,
                        "detections": [],
                    },
                }
            )
        elif instruction == "ignore_cancel":
            time.sleep(5.0)
            connection.send(
                {
                    "type": "result",
                    "request_id": request_id,
                    "result": {
                        "request_id": request_id,
                        "completion_status": "SUCCESS",
                        "success": True,
                        "detections": [],
                    },
                }
            )
        elif instruction == "crash":
            raise SystemExit(7)


def _options(instruction: str) -> PipelineOptions:
    return PipelineOptions(
        mode="TARGETED",
        instruction=instruction,
        request_id="req",
        observation=ObservationInfo(
            observation_id="obs-1",
            stamp_sim_s=1.0,
            frame_id="cam",
            optical_frame_id="cam_optical",
            width=4,
            height=4,
            reset_generation=0,
            received_wall_s=0.0,
        ),
    )


def _client() -> PerceptionWorkerClient:
    return PerceptionWorkerClient(
        config_dir=".",
        profile_name="cpu_only",
        startup_timeout_s=2.0,
        cancel_terminate_grace_s=0.15,
        shutdown_timeout_s=1.0,
        start_method="fork",
        worker_target=fake_worker_target,
    )


def test_worker_start_run_progress_and_clean_shutdown():
    client = _client()
    try:
        started = client.start()
        assert started["ok"] is True
        assert client.is_alive()
        phases: list[str] = []
        outcome = client.run_request(
            request_id="req-1",
            rgb=np.zeros((4, 4, 3), dtype=np.uint8),
            queries=["cube"],
            options=_options("normal"),
            timeout_s=2.0,
            progress_callback=phases.append,
        )
        assert outcome.status == "RESULT"
        assert outcome.result_payload is not None
        assert outcome.result_payload["success"] is True
        assert phases == ["DETECTING"]
        assert (
            outcome.result_payload["pipeline_stats"]["worker_process_stats"]["worker_mode"]
            == "process"
        )
    finally:
        client.close()
    assert not client.is_alive()


def test_worker_cancel_suppresses_late_result():
    client = _client()
    try:
        client.start()
        cancel_flag = {"cancel": False}
        started = time.monotonic()

        def cancel_check() -> bool:
            if time.monotonic() - started > 0.05:
                cancel_flag["cancel"] = True
            return cancel_flag["cancel"]

        outcome = client.run_request(
            request_id="req-cancel",
            rgb=np.zeros((4, 4, 3), dtype=np.uint8),
            queries=["cube"],
            options=_options("late_result_after_cancel"),
            timeout_s=3.0,
            cancel_check=cancel_check,
        )
        assert outcome.status == "CANCELLED"
        assert outcome.result_payload is not None
        assert outcome.result_payload["completion_status"] == "CANCELLED"
        assert outcome.result_payload["success"] is False
        assert outcome.diagnostics["cancellation_ack_s"] is not None
        assert outcome.diagnostics["worker_completed_after_cancel"] is True
        assert outcome.diagnostics["worker_terminated"] is False
        assert client.stats.cancellation_count == 1
        assert client.stats.worker_completion_after_cancel_count == 1
        assert client.is_alive()
        # Worker remains usable after a cooperatively completed cancelled job.
        next_outcome = client.run_request(
            request_id="req-next",
            rgb=np.zeros((4, 4, 3), dtype=np.uint8),
            queries=["cube"],
            options=_options("normal"),
            timeout_s=2.0,
        )
        assert next_outcome.status == "RESULT"
        assert next_outcome.result_payload is not None
        assert next_outcome.result_payload["success"] is True
    finally:
        client.close()


def test_worker_timeout_discards_result_and_terminates_when_ignored():
    client = _client()
    try:
        client.start()
        outcome = client.run_request(
            request_id="req-timeout",
            rgb=np.zeros((4, 4, 3), dtype=np.uint8),
            queries=["cube"],
            options=_options("ignore_cancel"),
            timeout_s=0.08,
        )
        assert outcome.status == "TIMEOUT"
        assert outcome.result_payload is not None
        assert outcome.result_payload["completion_status"] == "TIMEOUT"
        assert outcome.result_payload["success"] is False
        assert outcome.diagnostics["worker_terminated"] is True
        assert outcome.diagnostics["worker_termination_s"] is not None
        assert not client.is_alive()
        assert client.stats.timeout_count == 1
        assert client.stats.worker_termination_count == 1
        # A fresh worker is started lazily for the next request.
        next_outcome = client.run_request(
            request_id="req-after-timeout",
            rgb=np.zeros((4, 4, 3), dtype=np.uint8),
            queries=["cube"],
            options=_options("normal"),
            timeout_s=2.0,
        )
        assert next_outcome.status == "RESULT"
        assert next_outcome.result_payload is not None
        assert next_outcome.result_payload["success"] is True
        assert client.stats.worker_start_count == 2
    finally:
        client.close()


def test_worker_crash_is_structured_and_recoverable():
    client = _client()
    try:
        client.start()
        outcome = client.run_request(
            request_id="req-crash",
            rgb=np.zeros((4, 4, 3), dtype=np.uint8),
            queries=["cube"],
            options=_options("crash"),
            timeout_s=2.0,
        )
        assert outcome.status == "WORKER_ERROR"
        assert outcome.result_payload is not None
        assert outcome.result_payload["failure_code"] == "WORKER_CRASHED"
        assert not client.is_alive()
        recovered = client.run_request(
            request_id="req-recover",
            rgb=np.zeros((4, 4, 3), dtype=np.uint8),
            queries=["cube"],
            options=_options("normal"),
            timeout_s=2.0,
        )
        assert recovered.status == "RESULT"
        assert recovered.result_payload is not None
        assert recovered.result_payload["success"] is True
    finally:
        client.close()


def test_worker_startup_timeout_is_bounded(monkeypatch):
    import embodied_perception.inference_worker as module

    def slow_start(connection, config_dir, model_root, profile_name, cancel_event):
        del connection, config_dir, model_root, profile_name, cancel_event
        time.sleep(3.0)

    client = PerceptionWorkerClient(
        config_dir=".",
        profile_name="cpu_only",
        startup_timeout_s=0.1,
        cancel_terminate_grace_s=0.1,
        shutdown_timeout_s=0.5,
        start_method="fork",
        worker_target=slow_start,
    )
    try:
        with pytest.raises(PerceptionError) as exc:
            client.start()
        assert exc.value.code == "WORKER_STARTUP_TIMEOUT"
        assert not client.is_alive()
    finally:
        client.close()
    del module
