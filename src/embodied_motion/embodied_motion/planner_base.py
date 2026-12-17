"""Shared joint-space planner orchestration, goal resolution, and validation."""

from __future__ import annotations

import math
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np

from embodied_sim.configuration import RobotConfig

from .collision_checker import CollisionChecker
from .configuration import MotionConfig
from .ik_solver import IkSolver
from .kinematics import KinematicsError, RobotKinematics
from .planning_scene import PlanningScene, SceneSnapshot
from .planning_types import (
    FailureReason,
    IkCandidate,
    PlanningResult,
    Pose,
)


@dataclass
class _BackendOutcome:
    path: list[np.ndarray] | None
    failure_reason: FailureReason
    message: str
    simplified: bool = False
    detail: dict[str, Any] | None = None


class JointSpacePlanner(ABC):
    """Common interface for joint-space planning backends."""

    backend_name = "base"

    def __init__(
        self,
        robot_cfg: RobotConfig,
        motion_cfg: MotionConfig,
        kinematics: RobotKinematics,
        ik_solver: IkSolver | None = None,
    ) -> None:
        self.robot_cfg = robot_cfg
        self.motion_cfg = motion_cfg
        self.kinematics = kinematics
        self.ik_solver = ik_solver

    @abstractmethod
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
        raise NotImplementedError

    @staticmethod
    def _path_length(path: list[np.ndarray]) -> float:
        if len(path) < 2:
            return 0.0
        return float(
            sum(float(np.linalg.norm(path[i + 1] - path[i])) for i in range(len(path) - 1))
        )

    def plan(
        self,
        start_configuration: Any,
        *,
        goal_configuration: Any = None,
        target_pose: Pose | None = None,
        frame_id: str | None = None,
        timeout_s: float | None = None,
        seed: int = 0,
        simplify: bool = True,
        scene: PlanningScene | None = None,
        snapshot: SceneSnapshot | None = None,
        checker: CollisionChecker | None = None,
    ) -> PlanningResult:
        started = time.perf_counter()
        if snapshot is None:
            if scene is None:
                raise ValueError("plan() requires scene or snapshot")
            snapshot = scene.snapshot()
        if checker is None:
            checker = snapshot.create_checker(self.robot_cfg, self.motion_cfg)
        timeout_value = (
            self.motion_cfg.planning.default_timeout_s if timeout_s is None else float(timeout_s)
        )
        if not math.isfinite(timeout_value) or timeout_value <= 0.0:
            timeout_value = self.motion_cfg.planning.default_timeout_s
        timeout_value = min(timeout_value, self.motion_cfg.planning.max_timeout_s)
        deadline = time.monotonic() + timeout_value

        def result_failure(
            reason: FailureReason,
            message: str,
            *,
            start: np.ndarray | None = None,
            goal: np.ndarray | None = None,
            ik_candidates: tuple[IkCandidate, ...] = (),
            detail: dict[str, Any] | None = None,
        ) -> PlanningResult:
            start_array = (
                np.asarray(start, dtype=float) if start is not None else np.zeros(7, dtype=float)
            )
            elapsed = time.perf_counter() - started
            if scene is not None and scene.version != snapshot.version:
                reason = FailureReason.SCENE_CHANGED
                message = "planning scene changed during planning request"
            return PlanningResult(
                success=False,
                backend=self.backend_name,
                start_configuration=start_array,
                goal_configuration=(np.asarray(goal, dtype=float) if goal is not None else None),
                geometric_path=(),
                scene_version=int(snapshot.version),
                reset_generation=int(snapshot.reset_generation),
                planning_time_s=float(elapsed),
                path_length=0.0,
                waypoint_count=0,
                validity_check_count=int(checker.state_check_count),
                min_sampled_clearance_m=0.0,
                failure_reason=reason,
                message=message,
                ik_candidates=ik_candidates,
                simplified=False,
                detail=detail or {},
            )

        try:
            start_q = self.kinematics.validate_configuration(
                start_configuration, reason=FailureReason.INVALID_START
            )
        except KinematicsError as exc:
            return result_failure(
                FailureReason.INVALID_START,
                f"invalid start configuration: {exc}",
                detail={"exception": str(exc)},
            )
        start_check = checker.check_state(start_q, gripper_width_m=snapshot.gripper_width_m)
        if not start_check.valid:
            return result_failure(
                FailureReason.START_IN_COLLISION,
                f"start configuration is in collision: {start_check.violating_pair}",
                start=start_q,
                detail={
                    "violating_category": start_check.violating_category,
                    "violating_pair": start_check.violating_pair,
                    "min_clearance_m": start_check.min_clearance_m,
                },
            )
        goals: list[np.ndarray] = []
        ik_candidates: tuple[IkCandidate, ...] = ()
        if goal_configuration is not None:
            try:
                goal_q = self.kinematics.validate_configuration(
                    goal_configuration, reason=FailureReason.INVALID_GOAL
                )
            except KinematicsError as exc:
                return result_failure(
                    FailureReason.INVALID_GOAL,
                    f"invalid goal configuration: {exc}",
                    start=start_q,
                )
            goal_check = checker.check_state(goal_q, gripper_width_m=snapshot.gripper_width_m)
            if not goal_check.valid:
                return result_failure(
                    FailureReason.GOAL_IN_COLLISION,
                    f"goal configuration is in collision: {goal_check.violating_pair}",
                    start=start_q,
                    goal=goal_q,
                    detail={
                        "violating_category": goal_check.violating_category,
                        "violating_pair": goal_check.violating_pair,
                        "min_clearance_m": goal_check.min_clearance_m,
                    },
                )
            goals = [goal_q]
        elif target_pose is not None:
            if self.ik_solver is None:
                return result_failure(
                    FailureReason.IK_FAILED,
                    "pose goal requested but no IK solver is configured",
                    start=start_q,
                )
            frame = frame_id or self.motion_cfg.robot_base_frame
            remaining = max(0.001, deadline - time.monotonic())
            ik_result = self.ik_solver.solve(
                target_pose,
                start_q,
                frame_id=frame,
                timeout_s=min(remaining, self.motion_cfg.ik.timeout_s),
                number_of_restarts=self.motion_cfg.ik.number_of_restarts,
                checker=checker,
                gripper_width_m=snapshot.gripper_width_m,
            )
            ik_candidates = ik_result.candidates
            if not ik_result.success or ik_result.solution is None:
                return result_failure(
                    FailureReason.IK_FAILED,
                    f"IK failed for pose goal: {ik_result.message}",
                    start=start_q,
                    ik_candidates=ik_candidates,
                    detail={"ik_failure_reason": ik_result.failure_reason.value},
                )
            valid_candidates = [
                candidate
                for candidate in ik_candidates
                if candidate.collision_valid and candidate.within_tolerance
            ]
            valid_candidates.sort(key=lambda candidate: (candidate.score, candidate.restart_index))
            seen: list[np.ndarray] = []
            for candidate in valid_candidates:
                if any(
                    np.max(np.abs(candidate.joint_positions - existing)) < 1e-6 for existing in seen
                ):
                    continue
                seen.append(candidate.joint_positions.copy())
                goals.append(candidate.joint_positions.copy())
                if len(goals) >= self.motion_cfg.planning.max_ik_goal_candidates:
                    break
            if not goals:
                goals = [ik_result.solution.copy()]
        else:
            return result_failure(
                FailureReason.INVALID_GOAL,
                "either goal_configuration or target_pose must be provided",
                start=start_q,
            )

        last_failure = FailureReason.NO_PATH
        last_message = "no path found"
        last_detail: dict[str, Any] = {}
        last_goal: np.ndarray | None = goals[0] if goals else None
        any_timeout = False
        for index, goal_q in enumerate(goals):
            last_goal = goal_q
            if np.allclose(start_q, goal_q, atol=1e-9):
                # Trivial path requires a valid goal state (already checked for joint
                # goals, and IK candidates are collision-checked).
                path = [start_q.copy()]
                validation = checker.validate_path(path, gripper_width_m=snapshot.gripper_width_m)
                if validation.valid:
                    if scene is not None and scene.version != snapshot.version:
                        return result_failure(
                            FailureReason.SCENE_CHANGED,
                            "planning scene changed during planning request",
                            start=start_q,
                            goal=goal_q,
                            ik_candidates=ik_candidates,
                        )
                    return PlanningResult(
                        success=True,
                        backend=self.backend_name,
                        start_configuration=start_q.copy(),
                        goal_configuration=goal_q.copy(),
                        geometric_path=(start_q.copy(),),
                        scene_version=int(snapshot.version),
                        reset_generation=int(snapshot.reset_generation),
                        planning_time_s=float(time.perf_counter() - started),
                        path_length=0.0,
                        waypoint_count=1,
                        validity_check_count=int(checker.state_check_count),
                        min_sampled_clearance_m=float(validation.min_clearance_m),
                        failure_reason=FailureReason.NONE,
                        message="start and goal configurations coincide",
                        ik_candidates=ik_candidates,
                        simplified=False,
                        detail={"candidate_index": index},
                    )
            now = time.monotonic()
            remaining = deadline - now
            if remaining <= 0.0:
                any_timeout = True
                last_failure = FailureReason.TIMEOUT
                last_message = "planning deadline exceeded before goal candidate"
                break
            candidates_left = len(goals) - index
            slice_budget = max(0.001, remaining / float(candidates_left))
            candidate_deadline = min(deadline, now + slice_budget)
            outcome = self._plan_backend(
                start_q,
                goal_q,
                checker,
                deadline=candidate_deadline,
                simplify=simplify,
                seed=int(seed),
                gripper_width_m=snapshot.gripper_width_m,
                scene_version=int(snapshot.version),
            )
            if outcome.path is None:
                last_failure = outcome.failure_reason
                last_message = outcome.message
                last_detail = dict(outcome.detail or {})
                if outcome.failure_reason is FailureReason.TIMEOUT:
                    any_timeout = True
                continue
            path = [np.asarray(q, dtype=float) for q in outcome.path]
            if (
                len(path) < 1
                or not np.allclose(path[0], start_q, atol=1e-6)
                or not np.allclose(path[-1], goal_q, atol=1e-6)
            ):
                last_failure = FailureReason.INVALID_PATH
                last_message = "backend path endpoints do not match start/goal"
                continue
            validation = checker.validate_path(path, gripper_width_m=snapshot.gripper_width_m)
            if not validation.valid:
                last_failure = FailureReason.INVALID_PATH
                last_message = "post-planning path validation failed: " + validation.message
                continue
            if scene is not None and scene.version != snapshot.version:
                return result_failure(
                    FailureReason.SCENE_CHANGED,
                    "planning scene changed during planning request",
                    start=start_q,
                    goal=goal_q,
                    ik_candidates=ik_candidates,
                )
            detail: dict[str, Any] = {"candidate_index": index}
            if outcome.detail:
                detail.update(outcome.detail)
            return PlanningResult(
                success=True,
                backend=self.backend_name,
                start_configuration=start_q.copy(),
                goal_configuration=goal_q.copy(),
                geometric_path=tuple(q.copy() for q in path),
                scene_version=int(snapshot.version),
                reset_generation=int(snapshot.reset_generation),
                planning_time_s=float(time.perf_counter() - started),
                path_length=self._path_length(path),
                waypoint_count=len(path),
                validity_check_count=int(checker.state_check_count),
                min_sampled_clearance_m=float(validation.min_clearance_m),
                failure_reason=FailureReason.NONE,
                message=outcome.message or "path found and validated",
                ik_candidates=ik_candidates,
                simplified=bool(outcome.simplified),
                detail=detail,
            )
        if any_timeout:
            last_failure = FailureReason.TIMEOUT
        failure_detail = dict(last_detail)
        failure_detail["timeout_s"] = timeout_value
        return result_failure(
            last_failure,
            last_message,
            start=start_q,
            goal=last_goal,
            ik_candidates=ik_candidates,
            detail=failure_detail,
        )
