"""Direct ROS message conversion helpers (no cv_bridge dependency)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from builtin_interfaces.msg import Duration, Time
from geometry_msgs.msg import TransformStamped
from sensor_msgs.msg import CameraInfo, Image, JointState


def make_stamp(time_s: float) -> Time:
    if not math.isfinite(float(time_s)):
        raise ValueError("timestamp must be finite")
    total_ns = max(0, int(round(float(time_s) * 1_000_000_000.0)))
    seconds, nanoseconds = divmod(total_ns, 1_000_000_000)
    return Time(sec=int(seconds), nanosec=int(nanoseconds))


def stamp_to_seconds(stamp: Time) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


def duration_to_seconds(duration: Duration) -> float:
    return float(duration.sec) + float(duration.nanosec) * 1e-9


def seconds_to_duration(seconds: float) -> Duration:
    if not math.isfinite(float(seconds)):
        raise ValueError("duration must be finite")
    sign = -1 if seconds < 0 else 1
    total_ns = int(round(abs(float(seconds)) * 1_000_000_000.0))
    secs, nanos = divmod(total_ns, 1_000_000_000)
    return Duration(sec=int(sign * secs), nanosec=int(sign * nanos))


def make_image_msg(
    array: np.ndarray,
    encoding: str,
    *,
    stamp_sim_s: float,
    frame_id: str,
) -> Image:
    array_np = np.asarray(array)
    if encoding == "rgb8":
        if array_np.ndim != 3 or array_np.shape[2] != 3 or array_np.dtype != np.uint8:
            raise ValueError(
                f"rgb8 requires uint8 HxWx3 array, got {array_np.shape} {array_np.dtype}"
            )
        height, width, _ = array_np.shape
        step = width * 3
        data = np.ascontiguousarray(array_np).tobytes()
    elif encoding == "32FC1":
        if array_np.ndim != 2:
            raise ValueError(f"32FC1 requires 2D array, got {array_np.shape}")
        height, width = array_np.shape
        step = width * 4
        data = np.ascontiguousarray(array_np, dtype="<f4").tobytes()
    else:
        raise ValueError(f"unsupported image encoding {encoding!r}")
    return Image(
        header=make_header(stamp_sim_s, frame_id),
        height=int(height),
        width=int(width),
        encoding=encoding,
        is_bigendian=0,
        step=int(step),
        data=data,
    )


def make_header(stamp_sim_s: float, frame_id: str) -> Any:
    from std_msgs.msg import Header

    return Header(stamp=make_stamp(stamp_sim_s), frame_id=frame_id)


def make_camera_info_msg(
    calibration: Any,
    *,
    stamp_sim_s: float,
    frame_id: str | None = None,
) -> CameraInfo:
    info = calibration.camera_info()
    message = CameraInfo()
    message.header = make_header(stamp_sim_s, frame_id or info["frame_id"])
    message.width = int(info["width"])
    message.height = int(info["height"])
    message.distortion_model = str(info["distortion_model"])
    message.d = [float(v) for v in info["d"]]
    message.k = [float(v) for v in info["k"]]
    message.r = [float(v) for v in info["r"]]
    message.p = [float(v) for v in info["p"]]
    return message


def make_joint_state_msg(snapshot: Any, *, stamp_sim_s: float) -> JointState:
    message = JointState()
    message.header = make_header(stamp_sim_s, "")
    message.name = list(snapshot.joint_names)
    message.position = [float(v) for v in snapshot.joint_positions]
    message.velocity = [float(v) for v in snapshot.joint_velocities]
    message.effort = []
    return message


def transform_record_to_msg(record: dict[str, Any], stamp_sim_s: float) -> TransformStamped:
    message = TransformStamped()
    message.header = make_header(stamp_sim_s, record["parent_frame_id"])
    message.child_frame_id = record["child_frame_id"]
    translation = record["translation"]
    rotation = record["rotation_xyzw"]
    message.transform.translation.x = float(translation[0])
    message.transform.translation.y = float(translation[1])
    message.transform.translation.z = float(translation[2])
    message.transform.rotation.x = float(rotation[0])
    message.transform.rotation.y = float(rotation[1])
    message.transform.rotation.z = float(rotation[2])
    message.transform.rotation.w = float(rotation[3])
    return message


def make_safety_status_msg(snapshot: Any, *, stamp_sim_s: float) -> Any:
    from embodied_interfaces.msg import SafetyStatus

    message = SafetyStatus()
    message.stamp = make_stamp(stamp_sim_s)
    message.state = str(snapshot.state)
    message.estop_engaged = bool(snapshot.estop_engaged)
    message.active_faults = list(snapshot.active_faults)
    message.message = str(snapshot.message)
    return message
