"""OMPL RRT-Connect joint-space planner with independent post-validation."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from .collision_checker import CollisionChecker
from .planner_base import JointSpacePlanner, _BackendOutcome
from .planning_types import FailureReason

_OMPL_RNG_INITIALIZED = False


class RRTConnectPlanner(JointSpacePlanner):
    """Sampling-based 7-DOF OMPL RRT-Connect planner."""

    backend_name = "rrt_connect"

    def _simplify_path(
        self,
        path: list[np.ndarray],
        checker: CollisionChecker,
        *,
        gripper_width_m: float,
        seed: int,
        deadline: float,
    ) -> tuple[list[np.ndarray], bool]:
        ompl_cfg = self.motion_cfg.planning.ompl
        iterations = int(ompl_cfg.simplification_iterations)
        if not ompl_cfg.simplification_enabled or iterations <= 0 or len(path) <= 2:
            return path, False
        rng = np.random.default_rng((int(seed) + int(ompl_cfg.simplification_seed)) % (2**32))
        simplified = list(path)
        changed = False
        for _ in range(iterations):
            if time.monotonic() >= deadline or len(simplified) <= 2:
                break
            count = len(simplified)
            i = int(rng.integers(0, count - 2))
            j = int(rng.integers(i + 2, count))
            first = simplified[i]
            second = simplified[j]
            motion = checker.check_motion(first, second, gripper_width_m=gripper_width_m)
            if motion.valid:
                simplified = simplified[: i + 1] + simplified[j:]
                changed = True
        return simplified, changed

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
        del scene_version
        if time.monotonic() >= deadline:
            return _BackendOutcome(
                None, FailureReason.TIMEOUT, "RRT-Connect deadline exceeded before start"
            )
        if math.isclose(float(np.max(np.abs(goal - start))), 0.0, abs_tol=1e-12):
            return _BackendOutcome(
                [start.copy()],
                FailureReason.NONE,
                "RRT-Connect start and goal coincide",
                simplified=False,
                detail={"planner": "rrt_connect"},
            )
        try:
            from ompl import base as ob
            from ompl import geometric as og
            from ompl import util as ompl_util
        except Exception as exc:  # noqa: BLE001
            return _BackendOutcome(
                None,
                FailureReason.BACKEND_ERROR,
                f"OMPL backend unavailable: {type(exc).__name__}: {exc}",
            )
        global _OMPL_RNG_INITIALIZED
        if not _OMPL_RNG_INITIALIZED:
            ompl_util.RNG.setSeed(int(seed) if int(seed) != 0 else 1)
            _OMPL_RNG_INITIALIZED = True
        ompl_cfg = self.motion_cfg.planning.ompl
        bounds = ob.RealVectorBounds(7)
        limits = np.asarray(self.robot_cfg.joint_position_limits, dtype=float)
        for index in range(7):
            bounds.setLow(index, float(limits[index, 0]))
            bounds.setHigh(index, float(limits[index, 1]))
        space = ob.RealVectorStateSpace(7)
        space.setBounds(bounds)
        ranges = limits[:, 1] - limits[:, 0]
        maximum_extent = float(math.sqrt(float(np.sum(ranges * ranges))))
        conservative_target = 0.5 * float(self.motion_cfg.collision.path_validation_max_step_rad)
        configured_fraction = float(ompl_cfg.longest_valid_segment_fraction)
        effective_fraction = min(
            configured_fraction,
            conservative_target / maximum_extent if maximum_extent > 0.0 else configured_fraction,
        )
        space.setLongestValidSegmentFraction(effective_fraction)
        space.setup()
        start_state = space.allocState()
        space.copyFromReals(start_state, [float(v) for v in start])
        goal_state = space.allocState()
        space.copyFromReals(goal_state, [float(v) for v in goal])
        checker_exception: list[str] = []

        def is_valid(state: Any) -> bool:
            try:
                values = np.asarray(space.copyToReals(state), dtype=float)
                return checker.is_state_valid(values, gripper_width_m=gripper_width_m)
            except Exception as exc:  # noqa: BLE001
                checker_exception.append(f"{type(exc).__name__}: {exc}")
                return False

        setup = og.SimpleSetup(space)
        planner = None
        try:
            setup.setStateValidityChecker(is_valid)
            setup.setStartAndGoalStates(start_state, goal_state)
            planner = og.RRTConnect(setup.getSpaceInformation())
            planner.setRange(float(ompl_cfg.rrt_connect_range_rad))
            setup.setPlanner(planner)
            setup.setup()
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return _BackendOutcome(
                    None, FailureReason.TIMEOUT, "RRT-Connect deadline exceeded before solve"
                )
            solve_started = time.monotonic()
            solve_status = setup.solve(float(remaining))
            solve_elapsed = time.monotonic() - solve_started
            if checker_exception:
                return _BackendOutcome(
                    None,
                    FailureReason.BACKEND_ERROR,
                    f"validity checker exception: {checker_exception[0]}",
                )
            if not setup.haveSolutionPath():
                status_text = str(solve_status)
                timed_out = bool(
                    "timeout" in status_text.lower()
                    or solve_elapsed >= remaining - 1e-3
                    or time.monotonic() >= deadline - 1e-3
                )
                return _BackendOutcome(
                    None,
                    FailureReason.TIMEOUT if timed_out else FailureReason.NO_PATH,
                    "RRT-Connect found no path within budget"
                    if timed_out
                    else f"RRT-Connect found no path (status={status_text})",
                    detail={
                        "ompl_status": status_text,
                        "solve_time_s": float(solve_elapsed),
                    },
                )
            solution = setup.getSolutionPath()
            state_count = int(solution.getStateCount())
            path = [
                np.asarray([float(v) for v in space.copyToReals(solution.getState(i))], dtype=float)
                for i in range(state_count)
            ]
            if not path:
                return _BackendOutcome(
                    None, FailureReason.INVALID_PATH, "OMPL returned an empty path"
                )
            path[0] = start.copy()
            path[-1] = goal.copy()
            validation = checker.validate_path(path, gripper_width_m=gripper_width_m)
            if not validation.valid:
                return _BackendOutcome(
                    None,
                    FailureReason.INVALID_PATH,
                    "OMPL path failed independent validation: " + validation.message,
                )
            simplified_flag = False
            if simplify:
                path, simplified_flag = self._simplify_path(
                    path,
                    checker,
                    gripper_width_m=gripper_width_m,
                    seed=int(seed),
                    deadline=deadline,
                )
                if simplified_flag:
                    post = checker.validate_path(path, gripper_width_m=gripper_width_m)
                    if not post.valid:
                        return _BackendOutcome(
                            None,
                            FailureReason.INVALID_PATH,
                            "simplified path failed independent validation: " + post.message,
                        )
            return _BackendOutcome(
                path,
                FailureReason.NONE,
                f"RRT-Connect path found with {len(path)} waypoints",
                simplified=simplified_flag,
                detail={
                    "ompl_status": str(solve_status),
                    "solve_time_s": float(solve_elapsed),
                    "planner_range_rad": float(ompl_cfg.rrt_connect_range_rad),
                    "effective_longest_valid_segment_fraction": float(effective_fraction),
                    "effective_longest_valid_segment_length_rad": float(
                        effective_fraction * maximum_extent
                    ),
                },
            )
        except Exception as exc:  # noqa: BLE001
            return _BackendOutcome(
                None,
                FailureReason.BACKEND_ERROR,
                f"OMPL backend error: {type(exc).__name__}: {exc}",
            )
        finally:
            if planner is not None:
                try:
                    planner.clear()
                except Exception:  # noqa: BLE001
                    pass
            try:
                setup.clear()
            except Exception:  # noqa: BLE001
                pass
            planner = None
            setup = None
