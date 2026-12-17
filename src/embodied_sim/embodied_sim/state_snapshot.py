"""Simulation state snapshots and canonical physical-state hashing."""

from __future__ import annotations

import hashlib
import json
import math
import struct
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class RobotStateSnapshot:
    sim_time_s: float
    reset_generation: int
    arm_positions: np.ndarray
    arm_velocities: np.ndarray
    finger_positions: np.ndarray
    finger_velocities: np.ndarray
    joint_names: tuple[str, ...]
    joint_positions: np.ndarray
    joint_velocities: np.ndarray
    tcp_position: np.ndarray
    tcp_quaternion_xyzw: tuple[float, float, float, float]

    def as_dict(self) -> dict[str, Any]:
        return {
            "sim_time_s": float(self.sim_time_s),
            "reset_generation": int(self.reset_generation),
            "joint_names": list(self.joint_names),
            "joint_positions": [float(v) for v in self.joint_positions],
            "joint_velocities": [float(v) for v in self.joint_velocities],
            "tcp_position": [float(v) for v in self.tcp_position],
            "tcp_quaternion_xyzw": [float(v) for v in self.tcp_quaternion_xyzw],
        }


def canonical_json_bytes(payload: Any) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )


def canonical_json_hash(payload: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def physical_state_hash(
    qpos: np.ndarray,
    qvel: np.ndarray,
    sim_time_s: float | None = None,
) -> str:
    """SHA-256 over exact little-endian float64 qpos/qvel bytes (and optional time).

    Reproducibility scope: identical platform, MuJoCo build, configuration, seed,
    and deterministic control sequence. Bitwise equality is not claimed across
    different architectures, libraries, or MuJoCo versions.
    """
    digest = hashlib.sha256()
    qpos_arr = np.ascontiguousarray(np.asarray(qpos, dtype="<f8"))
    qvel_arr = np.ascontiguousarray(np.asarray(qvel, dtype="<f8"))
    digest.update(b"qpos:")
    digest.update(struct.pack("<I", qpos_arr.size))
    digest.update(qpos_arr.tobytes())
    digest.update(b"qvel:")
    digest.update(struct.pack("<I", qvel_arr.size))
    digest.update(qvel_arr.tobytes())
    if sim_time_s is not None:
        if not math.isfinite(float(sim_time_s)):
            raise ValueError("sim_time_s must be finite for physical-state hashing")
        digest.update(b"time:")
        digest.update(struct.pack("<d", float(sim_time_s)))
    return digest.hexdigest()
