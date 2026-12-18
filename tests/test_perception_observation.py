"""Unit tests for the bounded synchronized RGB-D observation buffer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from embodied_perception.configuration import load_perception_config
from embodied_perception.observation_buffer import (
    ObservationBuffer,
    ObservationBundle,
    observation_id_for,
)
from embodied_perception.types import PerceptionError

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_perception_config(ROOT / "config")

pytestmark = pytest.mark.unit


def camera_info(width: int = 32, height: int = 24, frame_id: str = "camera_optical") -> dict:
    return {
        "width": width,
        "height": height,
        "frame_id": frame_id,
        "distortion_model": "plumb_bob",
        "d": [0.0, 0.0, 0.0, 0.0, 0.0],
        "k": [50.0, 0.0, width / 2.0, 0.0, 50.0, height / 2.0, 0.0, 0.0, 1.0],
        "r": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        "p": [50.0, 0.0, width / 2.0, 0.0, 0.0, 50.0, height / 2.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    }


def feed_observation(
    buffer: ObservationBuffer,
    stamp: float,
    *,
    gen: int = 0,
    width: int = 32,
    height: int = 24,
    frame_id: str = "camera_optical",
    rgb: np.ndarray | None = None,
    depth: np.ndarray | None = None,
) -> ObservationBundle | None:
    if rgb is None:
        rgb = np.zeros((height, width, 3), dtype=np.uint8)
        rgb[:, : width // 2, 0] = 200
    if depth is None:
        depth = np.full((height, width), 0.8, dtype=np.float32)
        depth[0, 0] = 0.0
    info = camera_info(width, height, frame_id)
    buffer.set_reset_generation(gen)
    bundle = buffer.ingest_color_image(
        rgb, stamp_sim_s=stamp, frame_id=frame_id, width=width, height=height
    )
    buffer.ingest_depth_image(
        depth, stamp_sim_s=stamp, frame_id=frame_id, width=width, height=height
    )
    buffer.ingest_color_camera_info(info, stamp_sim_s=stamp, frame_id=frame_id)
    bundle = buffer.ingest_depth_camera_info(info, stamp_sim_s=stamp, frame_id=frame_id)
    return bundle


def test_observation_id_format():
    assert observation_id_for(1.25, 2) == "obs-g2-t1250000000"


def test_synchronized_bundle_commit_and_immutable_copy():
    buffer = ObservationBuffer(CONFIG.rgbd)
    bundle = feed_observation(buffer, 1.5)
    assert bundle is not None
    assert bundle.info.observation_id == "obs-g0-t1500000000"
    assert bundle.info.width == 32 and bundle.info.height == 24
    assert bundle.info.depth_valid_pixels == 24 * 32 - 1
    assert bundle.info.depth_invalid_pixels == 1
    assert bundle.info.depth_min_m == pytest.approx(0.8)
    assert bundle.rgb.flags.writeable is False
    assert bundle.depth is not None and bundle.depth.flags.writeable is False
    assert buffer.latest() is bundle
    assert buffer.latest_id() == bundle.info.observation_id
    assert buffer.get(bundle.info.observation_id) is bundle
    assert buffer.stats()["bundles_committed"] == 1


def test_incomplete_bundle_is_not_committed():
    buffer = ObservationBuffer(CONFIG.rgbd)
    rgb = np.zeros((24, 32, 3), dtype=np.uint8)
    assert (
        buffer.ingest_color_image(rgb, stamp_sim_s=2.0, frame_id="cam", width=32, height=24) is None
    )
    buffer.ingest_depth_image(
        np.ones((24, 32), dtype=np.float32),
        stamp_sim_s=2.0,
        frame_id="cam",
        width=32,
        height=24,
    )
    info = camera_info(frame_id="cam")
    buffer.ingest_color_camera_info(info, stamp_sim_s=2.0, frame_id="cam")
    assert buffer.latest() is None
    bundle = buffer.ingest_depth_camera_info(info, stamp_sim_s=2.0, frame_id="cam")
    assert bundle is not None and buffer.latest() is bundle


def test_dimension_and_frame_mismatch_rejected():
    buffer = ObservationBuffer(CONFIG.rgbd)
    rgb = np.zeros((24, 32, 3), dtype=np.uint8)
    buffer.ingest_color_image(rgb, stamp_sim_s=1.0, frame_id="cam", width=32, height=24)
    with pytest.raises(PerceptionError) as exc:
        buffer.ingest_depth_image(
            np.ones((20, 32), dtype=np.float32),
            stamp_sim_s=1.0,
            frame_id="cam",
            width=32,
            height=24,
        )
    assert exc.value.code == "INVALID_DEPTH"
    with pytest.raises(PerceptionError) as exc:
        buffer.ingest_depth_image(
            np.ones((24, 32), dtype=np.float32),
            stamp_sim_s=1.0,
            frame_id="other_cam",
            width=32,
            height=24,
        )
    assert exc.value.code == "INCOMPATIBLE_FRAME"
    with pytest.raises(PerceptionError) as exc:
        buffer.ingest_color_image(
            np.zeros((20, 32, 3), dtype=np.uint8),
            stamp_sim_s=1.0,
            frame_id="cam",
            width=32,
            height=24,
        )
    assert exc.value.code == "INCOMPATIBLE_DIMENSIONS"
    bad_info = camera_info(frame_id="cam")
    bad_info["width"] = 16
    with pytest.raises(PerceptionError) as exc:
        buffer.ingest_color_camera_info(bad_info, stamp_sim_s=1.0, frame_id="cam")
    assert exc.value.code == "INCOMPATIBLE_DIMENSIONS"


def test_invalid_calibration_and_depth_dtype_rejected():
    info = camera_info(frame_id="cam")
    info["k"] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    with pytest.raises(PerceptionError) as exc:
        ObservationBundle.create(
            rgb=np.zeros((24, 32, 3), dtype=np.uint8),
            depth=np.ones((24, 32), dtype=np.float32),
            stamp_sim_s=1.0,
            frame_id="cam",
            optical_frame_id="cam_optical",
            reset_generation=0,
            color_camera_info=info,
            depth_camera_info=info,
        )
    assert exc.value.code == "INVALID_CALIBRATION"
    info = camera_info(frame_id="cam")
    with pytest.raises(PerceptionError):
        ObservationBundle.create(
            rgb=np.zeros((24, 32, 3), dtype=np.uint8),
            depth=np.ones((24, 32), dtype=np.float64),
            stamp_sim_s=1.0,
            frame_id="cam",
            optical_frame_id="cam_optical",
            reset_generation=0,
            color_camera_info=info,
            depth_camera_info=info,
        )
    with pytest.raises(PerceptionError) as exc:
        ObservationBundle.create(
            rgb=np.zeros((24, 32, 3), dtype=np.uint8),
            depth=np.ones((24, 32), dtype=np.float32),
            stamp_sim_s=1.0,
            frame_id="cam",
            optical_frame_id="cam_optical",
            reset_generation=0,
            color_camera_info=camera_info(frame_id="other"),
            depth_camera_info=info,
        )
    assert exc.value.code == "INVALID_CALIBRATION"


def test_stale_observation_and_reset_generation_invalidation():
    buffer = ObservationBuffer(CONFIG.rgbd)
    bundle = feed_observation(buffer, 1.0)
    assert bundle is not None
    buffer.update_sim_time(1.1)
    assert (
        buffer.stale_reason(bundle, current_sim_time_s=buffer.sim_time_s, current_generation=0)
        is None
    )
    assert buffer.freshness_label(bundle, current_sim_time_s=10.0, current_generation=0) == "AGED"
    stale = buffer.stale_reason(
        bundle,
        current_sim_time_s=1.0 + CONFIG.rgbd.max_observation_age_sim_s + 1.0,
        current_generation=0,
    )
    assert stale is not None and "exceeds limit" in stale
    # Reset invalidates old observations for current-generation queries.
    buffer.set_reset_generation(1)
    assert buffer.get_current(bundle.info.observation_id) is None
    assert buffer.get(bundle.info.observation_id) is bundle
    stale_reset = buffer.stale_reason(bundle, current_sim_time_s=1.1, current_generation=1)
    assert stale_reset is not None and "reset generation" in stale_reset
    assert (
        buffer.freshness_label(bundle, current_sim_time_s=1.1, current_generation=1)
        == "RESET_INVALIDATED"
    )


def test_bounded_buffer_prunes_oldest_observation():
    buffer = ObservationBuffer(CONFIG.rgbd)
    max_size = CONFIG.rgbd.buffer_size
    for index in range(max_size + 3):
        feed_observation(buffer, 10.0 + index)
    stats = buffer.stats()
    assert stats["buffered_observation_count"] == max_size
    assert stats["bundles_pruned"] == 3
    assert buffer.get("obs-g0-t10000000000") is None
    assert buffer.latest() is not None


def test_wait_for_observation_timeout_and_explicit_id():
    buffer = ObservationBuffer(CONFIG.rgbd)
    assert buffer.wait_for_observation(timeout_s=0.01) is None
    bundle = feed_observation(buffer, 3.0)
    assert bundle is not None
    found = buffer.wait_for_observation(observation_id=bundle.info.observation_id, timeout_s=0.01)
    assert found is bundle
    assert buffer.wait_for_observation(observation_id="missing", timeout_s=0.01) is None
