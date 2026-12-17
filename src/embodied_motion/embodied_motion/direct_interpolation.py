"""Direct joint-space interpolation baseline with equivalent collision validation."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from .collision_checker import CollisionChecker
from .planner_base import JointSpacePlanner, _BackendOutcome
from .planning_types import FailureReason


class DirectInterpolationPlanner(JointSpacePlanner):
    """Straight joint-space path validated with the shared collision checker."""

    backend_name = "direct_interpolation"

    def _plan_backend(
        self,
        start: np.ndarray,
        goal: np.ndarray,
        checker: CollisionChecker,
        *,
        deadline: float,
        simplify: bool,
        seed: int,
        gripper_width_m: float,
        scene_version: int,
    ) -> _BackendOutcome:
        del simplify, seed, scene_version
        if time.monotonic() >= deadline:
            return _BackendOutcome(
                None, FailureReason.TIMEOUT, "direct interpolation deadline exceeded"
            )
        if math.isclose(float(np.max(np.abs(goal - start))), 0.0, abs_tol=1e-12):
            return _BackendOutcome(
                [start.copy()],
                FailureReason.NONE,
                "direct interpolation path is a single state",
                simplified=False,
                detail={"planner": "direct_interpolation"},
            )
        validation = checker.validate_path([start, goal], gripper_width_m=gripper_width_m)
        if not validation.valid:
            detail: dict[str, Any] = {
                "planner": "direct_interpolation",
                "checked_states": int(validation.checked_states),
                "intermediate_collision": bool(validation.intermediate_collision),
                "failed_segment_index": validation.failed_segment_index,
                "failed_interpolation_index": validation.failed_interpolation_index,
                "message": validation.message,
            }
            if validation.collision is not None:
                detail.update(
                    {
                        "violating_category": validation.collision.violating_category,
                        "violating_pair": validation.collision.violating_pair,
                        "min_clearance_m": validation.collision.min_clearance_m,
                    }
                )
            return _BackendOutcome(
                None,
                FailureReason.INVALID_PATH,
                f"direct interpolation rejected: {validation.message}",
                simplified=False,
                detail=detail,
            )
        return _BackendOutcome(
            [start.copy(), goal.copy()],
            FailureReason.NONE,
            "direct interpolation path validated",
            simplified=False,
            detail={"planner": "direct_interpolation"},
        )
