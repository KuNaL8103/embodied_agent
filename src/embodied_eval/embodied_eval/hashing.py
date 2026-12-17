"""Canonical hashing utilities for evaluation identities and physical state."""

from __future__ import annotations

import hashlib
import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np


def canonical_json_bytes(payload: Any) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )


def canonical_hash(payload: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def scenario_identity_hash(
    scenario_name: str, seed: int, canonical_scenario: dict[str, Any]
) -> str:
    return canonical_hash(
        {
            "kind": "scenario_identity",
            "scenario_name": str(scenario_name),
            "seed": int(seed),
            "scenario": canonical_scenario,
        }
    )


def configuration_hash(paths: list[Path | str]) -> str:
    digest = hashlib.sha256()
    for raw in sorted(str(Path(path)) for path in paths):
        path = Path(raw)
        if not path.is_file():
            raise FileNotFoundError(f"configuration file not found: {path}")
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def physical_state_hash(
    qpos: np.ndarray,
    qvel: np.ndarray,
    sim_time_s: float | None = None,
) -> str:
    """SHA-256 over exact little-endian float64 qpos/qvel bytes (and optional time)."""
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
            raise ValueError("sim_time_s must be finite")
        digest.update(b"time:")
        digest.update(struct.pack("<d", float(sim_time_s)))
    return digest.hexdigest()


def episode_identity(
    scenario_name: str,
    seed: int,
    category: str,
    episode_index: int,
) -> str:
    return f"{scenario_name}:{category}:seed{int(seed)}:ep{int(episode_index):03d}"
