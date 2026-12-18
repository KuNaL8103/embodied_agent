"""Image validation and conversion utilities for perception.

Perception inputs are RGB uint8 arrays of shape ``(height, width, 3)``. No
implicit BGR conversion or channel reordering is performed.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .types import PerceptionError


def validate_rgb_uint8(
    image: np.ndarray,
    *,
    name: str = "rgb_image",
    min_width: int = 16,
    min_height: int = 16,
    max_width: int = 8192,
    max_height: int = 8192,
) -> np.ndarray:
    """Validate an RGB uint8 image and return a contiguous C-order copy.

    The channel order is accepted as RGB; callers must not pass BGR images.
    """

    if not isinstance(image, np.ndarray):
        raise PerceptionError(
            "INVALID_IMAGE", f"{name} must be a numpy array", stage="image_validation"
        )
    if image.ndim != 3 or image.shape[2] != 3:
        raise PerceptionError(
            "INVALID_IMAGE",
            f"{name} must have shape (H, W, 3), got {image.shape}",
            stage="image_validation",
        )
    if image.dtype != np.uint8:
        raise PerceptionError(
            "INVALID_IMAGE",
            f"{name} must have dtype uint8, got {image.dtype}",
            stage="image_validation",
        )
    height, width = int(image.shape[0]), int(image.shape[1])
    if width < min_width or height < min_height:
        raise PerceptionError(
            "INVALID_IMAGE",
            f"{name} dimensions {width}x{height} below minimum {min_width}x{min_height}",
            stage="image_validation",
        )
    if width > max_width or height > max_height:
        raise PerceptionError(
            "INVALID_IMAGE",
            f"{name} dimensions {width}x{height} exceed maximum {max_width}x{max_height}",
            stage="image_validation",
        )
    return np.ascontiguousarray(image, dtype=np.uint8).copy()


def validate_binary_mask(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    array = np.asarray(mask)
    if array.shape != (int(height), int(width)):
        raise PerceptionError(
            "INVALID_MASK",
            f"mask shape {array.shape} does not match image {(int(height), int(width))}",
            stage="mask_validation",
        )
    if array.dtype == np.bool_:
        return array
    if array.dtype == np.uint8:
        unique = np.unique(array)
        if np.all((unique == 0) | (unique == 1)):
            return array.astype(bool)
    if array.dtype == np.float32 or array.dtype == np.float64:
        if np.isfinite(array).all() and np.all((array == 0.0) | (array == 1.0)):
            return array.astype(bool)
    raise PerceptionError(
        "INVALID_MASK", "mask must be binary bool/0-1 values", stage="mask_validation"
    )


def to_pil_rgb(image: np.ndarray):
    from PIL import Image

    validated = validate_rgb_uint8(image)
    return Image.fromarray(validated, mode="RGB")


def rgb_from_image_message_data(
    data: bytes | bytearray | memoryview,
    *,
    encoding: str,
    width: int,
    height: int,
    step: int,
    is_bigendian: int = 0,
) -> np.ndarray:
    """Decode a direct ROS sensor_msgs/Image payload into RGB uint8 HxWx3."""

    if encoding != "rgb8":
        raise PerceptionError(
            "INVALID_IMAGE",
            f"unsupported RGB image encoding {encoding!r}; expected rgb8",
            stage="observation_buffer",
        )
    if width <= 0 or height <= 0:
        raise PerceptionError(
            "INVALID_IMAGE",
            f"image dimensions must be positive, got {width}x{height}",
            stage="observation_buffer",
        )
    expected_row = int(width) * 3
    if int(step) < expected_row:
        raise PerceptionError(
            "INVALID_IMAGE",
            f"image step {step} is smaller than required row size {expected_row}",
            stage="observation_buffer",
        )
    if int(is_bigendian) != 0:
        raise PerceptionError(
            "INVALID_IMAGE", "big-endian RGB8 images are not supported", stage="observation_buffer"
        )
    payload = bytes(data)
    expected = int(step) * int(height)
    if len(payload) < expected:
        raise PerceptionError(
            "INVALID_IMAGE",
            f"RGB payload length {len(payload)} shorter than expected {expected}",
            stage="observation_buffer",
        )
    rows = np.frombuffer(payload, dtype=np.uint8, count=expected).reshape((height, step))
    rgb = rows[:, :expected_row].reshape((height, width, 3))
    return np.ascontiguousarray(rgb).copy()


def depth_from_float32_message_data(
    data: bytes | bytearray | memoryview,
    *,
    encoding: str,
    width: int,
    height: int,
    step: int,
    is_bigendian: int = 0,
) -> np.ndarray:
    """Decode a direct ROS sensor_msgs/Image 32FC1 payload into float32 HxW."""

    if encoding != "32FC1":
        raise PerceptionError(
            "INVALID_DEPTH",
            f"unsupported depth encoding {encoding!r}; expected 32FC1",
            stage="observation_buffer",
        )
    if width <= 0 or height <= 0:
        raise PerceptionError(
            "INVALID_DEPTH",
            f"depth dimensions must be positive, got {width}x{height}",
            stage="observation_buffer",
        )
    expected_row = int(width) * 4
    if int(step) < expected_row:
        raise PerceptionError(
            "INVALID_DEPTH",
            f"depth step {step} is smaller than required row size {expected_row}",
            stage="observation_buffer",
        )
    if int(is_bigendian) != 0:
        raise PerceptionError(
            "INVALID_DEPTH",
            "big-endian 32FC1 images are not supported",
            stage="observation_buffer",
        )
    payload = bytes(data)
    expected = int(step) * int(height)
    if len(payload) < expected:
        raise PerceptionError(
            "INVALID_DEPTH",
            f"depth payload length {len(payload)} shorter than expected {expected}",
            stage="observation_buffer",
        )
    rows = np.frombuffer(payload, dtype="<f4", count=expected // 4).reshape((height, step // 4))
    depth = rows[:, :width].astype(np.float32, copy=True)
    return np.ascontiguousarray(depth)


def camera_info_to_dict(message: Any) -> dict[str, Any]:
    return {
        "width": int(message.width),
        "height": int(message.height),
        "distortion_model": str(message.distortion_model),
        "d": [float(v) for v in message.d],
        "k": [float(v) for v in message.k],
        "r": [float(v) for v in message.r],
        "p": [float(v) for v in message.p],
    }


def validate_camera_info(
    info: dict[str, Any],
    *,
    width: int,
    height: int,
    frame_id: str | None = None,
    context: str = "camera_info",
) -> None:
    if int(info.get("width", -1)) != int(width) or int(info.get("height", -1)) != int(height):
        raise PerceptionError(
            "INVALID_CALIBRATION",
            f"{context} dimensions {info.get('width')}x{info.get('height')} do not match "
            f"image {width}x{height}",
            stage="observation_buffer",
        )
    k = info.get("k", [])
    if not isinstance(k, list) or len(k) != 9 or not all(np.isfinite(k)):
        raise PerceptionError(
            "INVALID_CALIBRATION",
            f"{context}.k must contain 9 finite values",
            stage="observation_buffer",
        )
    if float(k[0]) <= 0.0 or float(k[4]) <= 0.0:
        raise PerceptionError(
            "INVALID_CALIBRATION",
            f"{context} focal lengths must be positive",
            stage="observation_buffer",
        )
    if frame_id is not None and "frame_id" in info and info["frame_id"] != frame_id:
        raise PerceptionError(
            "INVALID_CALIBRATION",
            f"{context} frame {info['frame_id']!r} does not match image frame {frame_id!r}",
            stage="observation_buffer",
        )
