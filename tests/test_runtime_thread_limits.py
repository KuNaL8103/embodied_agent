"""Focused runtime thread-limit tests for perception worker processes."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.unit


def test_worker_process_resource_defaults_no_extra_thread_pools():
    env = {
        key: value
        for key, value in os.environ.items()
        if key
        not in {
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "OPENCV_FOR_THREADS_NUM",
            "TOKENIZERS_PARALLELISM",
        }
    }
    script = """
import json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path("src/embodied_perception").resolve()))
from embodied_perception.configuration import load_perception_config
from embodied_perception.inference_worker import _configure_worker_process_resources
config = load_perception_config(Path("config"))
info = _configure_worker_process_resources(config)
print(json.dumps({
    "info": info,
    "env": {key: os.environ.get(key) for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "OPENCV_FOR_THREADS_NUM",
        "TOKENIZERS_PARALLELISM",
    )},
    "opencv_threads": __import__("cv2").getNumThreads(),
    "affinity": sorted(os.sched_getaffinity(0)),
    "nice": os.getpriority(os.PRIO_PROCESS, 0),
}))
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60.0,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout.strip().splitlines()[-1])
    assert payload["info"]["requested_threads"] == 2
    assert payload["info"]["opencv_threads"] == 1
    assert payload["opencv_threads"] == 1
    assert payload["info"]["tokenizers_parallelism"] == "false"
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "OPENCV_FOR_THREADS_NUM",
    ):
        assert payload["env"][key] == "1"
    assert payload["env"]["TOKENIZERS_PARALLELISM"] == "false"
    assert payload["nice"] >= 5
    available = sorted(os.sched_getaffinity(0))
    if len(available) >= 4:
        assert payload["affinity"] == available[-2:]
        assert not set(payload["affinity"]) & set(available[:-2])
    else:
        assert payload["affinity"] == available
