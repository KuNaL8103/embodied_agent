"""Thin ROS 2 service wrapper around the ROS-independent motion-planning library."""

from __future__ import annotations

import json
import math
import os
import signal
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from diagnostic_msgs.msg import DiagnosticArray
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from embodied_interfaces.srv import PlanJointPath, SolveIK, UpdatePlanningScene
from embodied_sim.configuration import load_robot_config

from .configuration import load_motion_config
from .direct_interpolation import DirectInterpolationPlanner
from .ik_solver import IkSolver
from .kinematics import KinematicsError, RobotKinematics
from .planning_scene import PlanningScene
from .planning_types import (
    FailureReason,
    PlanningResult,
    Pose,
    TimedTrajectory,
    TimingResult,
)
from .rrt_connect import RRTConnectPlanner
from .trajectory_timing import TrajectoryTimer
from .trajectory_validation import TrajectoryValidator


def _duration_from_seconds(seconds: float) -> Duration:
    value = max(0.0, float(seconds))
    sec = int(math.floor(value))
    nanosec = int(round((value - sec) * 1e9))
    if nanosec >= 1_000_000_000:
        sec += 1
        nanosec -= 1_000_000_000
    return Duration(sec=sec, nanosec=nanosec)


def pose_from_ros_message(message: Any) -> Pose:
    position = message.position
    orientation = message.orientation
    return Pose(
        (float(position.x), float(position.y), float(position.z)),
        (float(orientation.x), float(orientation.y), float(orientation.z), float(orientation.w)),
    )


def build_ros_joint_trajectory(trajectory: TimedTrajectory, robot_cfg: Any) -> JointTrajectory:
    message = JointTrajectory()
    message.joint_names = list(robot_cfg.ros_joint_names)
    for index in range(len(trajectory.times_s)):
        point = JointTrajectoryPoint()
        point.positions = [float(v) for v in trajectory.positions[index]]
        point.velocities = [float(v) for v in trajectory.velocities[index]]
        if trajectory.accelerations is not None:
            point.accelerations = [float(v) for v in trajectory.accelerations[index]]
        point.time_from_start = _duration_from_seconds(float(trajectory.times_s[index]))
        message.points.append(point)
    return message


class MotionServiceNode(Node):
    def __init__(self) -> None:
        super().__init__("motion_service_node")
        self.declare_parameter("config_dir", "")
        self.declare_parameter("motion_config", "")
        self.declare_parameter("joint_states_topic", "/joint_states")
        self.declare_parameter("diagnostics_topic", "/diagnostics")
        config_dir_raw = str(self.get_parameter("config_dir").value or "")
        config_dir = config_dir_raw or None
        motion_config_raw = str(self.get_parameter("motion_config").value or "")
        joint_states_topic = str(self.get_parameter("joint_states_topic").value or "/joint_states")
        diagnostics_topic = str(self.get_parameter("diagnostics_topic").value or "/diagnostics")
        self.robot_cfg = load_robot_config(Path(config_dir) if config_dir else None)
        self.motion_cfg = load_motion_config(
            Path(config_dir) if config_dir else None,
            config_file=motion_config_raw or None,
        )
        self.kinematics = RobotKinematics(self.robot_cfg, config_dir=config_dir)
        self.scene = PlanningScene(self.robot_cfg, self.motion_cfg)
        self.ik_solver = IkSolver(self.kinematics, self.motion_cfg)
        self.direct_planner = DirectInterpolationPlanner(
            self.robot_cfg, self.motion_cfg, self.kinematics, self.ik_solver
        )
        self.rrt_planner = RRTConnectPlanner(
            self.robot_cfg, self.motion_cfg, self.kinematics, self.ik_solver
        )
        self.timer_backend = TrajectoryTimer(self.robot_cfg, self.motion_cfg)
        self.validator = TrajectoryValidator(self.robot_cfg, self.motion_cfg)
        self._plan_semaphore = threading.BoundedSemaphore(
            self.motion_cfg.services.max_concurrent_plans
        )
        self._scene_lock = threading.RLock()
        self._callback_group = ReentrantCallbackGroup()
        # High-rate state listeners run on a dedicated lightweight
        # single-threaded executor so service callbacks remain concurrent
        # without MultiThreadedExecutor dispatch overhead on every message.
        self.io_node = Node(f"motion_service_io_{os.getpid()}_{id(self)}", context=self.context)
        self._io_executor = SingleThreadedExecutor()
        self._io_executor.add_node(self.io_node)
        self._last_joint_warning_wall = 0.0
        self._diagnostics_reset_generation: int | None = None
        qos_sensor = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        self.io_node.create_subscription(
            JointState,
            joint_states_topic,
            self._on_joint_state,
            qos_sensor,
        )
        self.io_node.create_subscription(
            DiagnosticArray,
            diagnostics_topic,
            self._on_diagnostics,
            QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE),
        )
        self.solve_ik_service = self.create_service(
            SolveIK,
            self.motion_cfg.services.solve_ik,
            self._handle_solve_ik,
            callback_group=self._callback_group,
        )
        self.plan_path_service = self.create_service(
            PlanJointPath,
            self.motion_cfg.services.plan_joint_path,
            self._handle_plan_joint_path,
            callback_group=self._callback_group,
        )
        self.update_scene_service = self.create_service(
            UpdatePlanningScene,
            self.motion_cfg.services.update_planning_scene,
            self._handle_update_planning_scene,
            callback_group=self._callback_group,
        )
        self._io_thread = threading.Thread(
            target=self._spin_io_executor, name="motion_service_io_spin", daemon=True
        )
        self._io_thread.start()
        self.get_logger().info(
            "motion_service_node ready: "
            f"ik={self.motion_cfg.services.solve_ik} "
            f"plan={self.motion_cfg.services.plan_joint_path} "
            f"scene={self.motion_cfg.services.update_planning_scene}"
        )

    # --------------------------------------------------------------- callbacks
    def _on_joint_state(self, msg: JointState) -> None:
        name_to_position = {
            str(name): float(value) for name, value in zip(msg.name, msg.position, strict=False)
        }
        arm_names = self.robot_cfg.ros_joint_names
        if any(name not in name_to_position for name in arm_names):
            return
        arm = np.array([name_to_position[name] for name in arm_names], dtype=float)
        if not np.isfinite(arm).all():
            return
        finger_names = self.robot_cfg.ros_gripper_joints
        width = None
        if all(name in name_to_position for name in finger_names):
            candidate = float(sum(name_to_position[name] for name in finger_names))
            if math.isfinite(candidate) and 0.0 <= candidate <= 0.08 + 1e-6:
                width = min(max(candidate, 0.0), 0.08)
        stamp = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
        try:
            self.scene.update_robot_state(
                arm,
                gripper_width_m=width,
                timestamp_s=stamp if stamp > 0.0 else None,
            )
        except Exception as exc:  # noqa: BLE001
            now = time.monotonic()
            if now - self._last_joint_warning_wall > 2.0:
                self._last_joint_warning_wall = now
                self.get_logger().warning(f"ignored invalid /joint_states update: {exc}")

    def _on_diagnostics(self, msg: DiagnosticArray) -> None:
        for status in msg.status:
            if str(status.name) != "simulation":
                continue
            for kv in status.values:
                if str(kv.key) == "reset_generation":
                    try:
                        generation = int(float(kv.value))
                    except (TypeError, ValueError):
                        continue
                    if generation != self._diagnostics_reset_generation:
                        self._diagnostics_reset_generation = generation
                        with self._scene_lock:
                            self.scene.update_reset_generation(generation)

    # ----------------------------------------------------------------- helpers
    def _acquire_planner(self) -> bool:
        return bool(self._plan_semaphore.acquire(blocking=False))

    def _release_planner(self) -> None:
        self._plan_semaphore.release()

    def _failure_reason_from_exception(self, exc: Exception) -> str:
        if isinstance(exc, KinematicsError):
            return exc.reason.value
        return FailureReason.INVALID_INPUT.value

    # ------------------------------------------------------------------ solve
    def _handle_solve_ik(self, request: Any, response: Any) -> Any:
        if not self._acquire_planner():
            response.success = False
            response.message = "motion service busy: bounded planning concurrency reached"
            response.failure_reason = FailureReason.PLANNER_BUSY.value
            return response
        try:
            started = time.monotonic()
            if request.seed_joint_positions:
                seed = list(request.seed_joint_positions)
            else:
                seed = list(self.scene.robot_joint_positions)
            try:
                target = pose_from_ros_message(request.target_pose)
            except ValueError as exc:
                response.success = False
                response.message = f"invalid target pose: {exc}"
                response.failure_reason = FailureReason.INVALID_POSE.value
                return response
            frame = str(request.frame_id or self.motion_cfg.robot_base_frame)
            pos_tol = (
                float(request.position_tolerance_m) if request.position_tolerance_m > 0.0 else None
            )
            ori_tol = (
                float(request.orientation_tolerance_rad)
                if request.orientation_tolerance_rad > 0.0
                else None
            )
            max_iterations = int(request.max_iterations) if request.max_iterations != 0 else None
            if max_iterations is not None and max_iterations < 0:
                response.success = False
                response.message = "max_iterations must be positive"
                response.failure_reason = FailureReason.INVALID_INPUT.value
                return response
            timeout_s = float(request.timeout_sec) if request.timeout_sec > 0.0 else None
            restarts = int(request.number_of_restarts) if request.number_of_restarts != 0 else None
            if restarts is not None and restarts < 0:
                response.success = False
                response.message = "number_of_restarts must be positive"
                response.failure_reason = FailureReason.INVALID_INPUT.value
                return response
            snapshot = self.scene.snapshot()
            checker = snapshot.create_checker(self.robot_cfg, self.motion_cfg)
            result = self.ik_solver.solve(
                target,
                seed,
                frame_id=frame,
                position_tolerance_m=pos_tol,
                orientation_tolerance_rad=ori_tol,
                maximum_iterations=max_iterations,
                timeout_s=timeout_s,
                number_of_restarts=restarts,
                checker=checker,
                gripper_width_m=snapshot.gripper_width_m,
            )
            if self.scene.version != snapshot.version:
                response.success = False
                response.message = "planning scene changed during IK request"
                response.failure_reason = FailureReason.SCENE_CHANGED.value
                return response
            response.success = bool(result.success)
            response.joint_positions = (
                [float(v) for v in result.solution] if result.solution is not None else []
            )
            response.position_error_m = (
                float(result.position_error_m) if math.isfinite(result.position_error_m) else 0.0
            )
            response.orientation_error_rad = (
                float(result.orientation_error_rad)
                if math.isfinite(result.orientation_error_rad)
                else 0.0
            )
            response.message = result.message
            response.failure_reason = result.failure_reason.value
            response.solve_time_sec = float(time.monotonic() - started)
            response.restarts_used = int(result.restarts_used)
            response.iterations = int(result.iterations)
            return response
        except Exception as exc:  # noqa: BLE001
            response.success = False
            response.message = f"IK service failure: {type(exc).__name__}: {exc}"
            response.failure_reason = self._failure_reason_from_exception(exc)
            return response
        finally:
            self._release_planner()

    # ------------------------------------------------------------------- plan
    def _handle_plan_joint_path(self, request: Any, response: Any) -> Any:
        if not self._acquire_planner():
            response.success = False
            response.message = "motion service busy: bounded planning concurrency reached"
            response.failure_reason = FailureReason.PLANNER_BUSY.value
            return response
        try:
            started = time.monotonic()
            backend = str(
                request.planning_backend or self.motion_cfg.services.default_planning_backend
            )
            planner_map = {
                "rrt_connect": self.rrt_planner,
                "direct_interpolation": self.direct_planner,
            }
            if backend not in planner_map:
                response.success = False
                response.message = f"unsupported planning backend {backend!r}"
                response.failure_reason = FailureReason.INVALID_INPUT.value
                response.planning_backend = backend
                response.scene_version = self.scene.version
                return response
            planner = planner_map[backend]
            snapshot = self.scene.snapshot()
            if request.expected_scene_version != 0 and int(request.expected_scene_version) != int(
                snapshot.version
            ):
                response.success = False
                response.message = (
                    f"planning scene version mismatch: expected "
                    f"{request.expected_scene_version}, current {snapshot.version}"
                )
                response.failure_reason = FailureReason.SCENE_CHANGED.value
                response.planning_backend = backend
                response.scene_version = snapshot.version
                response.reset_generation = snapshot.reset_generation
                return response
            checker = snapshot.create_checker(self.robot_cfg, self.motion_cfg)
            start = (
                list(request.start_joint_positions)
                if request.start_joint_positions
                else list(snapshot.robot_joint_positions)
            )
            goal = None
            target_pose = None
            frame_id = str(request.frame_id or self.motion_cfg.robot_base_frame)
            if request.use_pose_goal:
                try:
                    target_pose = pose_from_ros_message(request.target_pose)
                except ValueError as exc:
                    response.success = False
                    response.message = f"invalid target pose: {exc}"
                    response.failure_reason = FailureReason.INVALID_POSE.value
                    response.scene_version = snapshot.version
                    response.planning_backend = backend
                    return response
            else:
                goal = list(request.goal_joint_positions)
            timeout_s = (
                float(request.timeout_sec)
                if request.timeout_sec > 0.0
                else float(self.motion_cfg.planning.default_timeout_s)
            )
            result: PlanningResult = planner.plan(
                start,
                goal_configuration=goal,
                target_pose=target_pose,
                frame_id=frame_id,
                timeout_s=timeout_s,
                seed=0,
                simplify=True,
                scene=self.scene,
                snapshot=snapshot,
                checker=checker,
            )
            if not result.success:
                response.success = False
                response.message = result.message
                response.failure_reason = result.failure_reason.value
                response.planning_backend = backend
                response.scene_version = result.scene_version
                response.reset_generation = result.reset_generation
                response.planning_time_sec = float(time.monotonic() - started)
                return response
            timing: TimingResult = self.timer_backend.time_parameterize(
                result.geometric_path,
                checker=checker,
                scene_version=snapshot.version,
                gripper_width_m=snapshot.gripper_width_m,
            )
            if self.scene.version != snapshot.version:
                response.success = False
                response.message = "planning scene changed during planning request"
                response.failure_reason = FailureReason.SCENE_CHANGED.value
                response.scene_version = self.scene.version
                response.reset_generation = self.scene.reset_generation
                response.planning_backend = backend
                return response
            if not timing.success or timing.trajectory is None:
                response.success = False
                response.message = timing.message
                response.failure_reason = timing.failure_reason.value
                response.planning_backend = backend
                response.scene_version = snapshot.version
                response.reset_generation = snapshot.reset_generation
                response.planning_time_sec = float(time.monotonic() - started)
                return response
            response.success = True
            response.trajectory = build_ros_joint_trajectory(timing.trajectory, self.robot_cfg)
            response.message = f"{result.message}; {timing.message}"
            response.failure_reason = FailureReason.NONE.value
            response.planning_backend = backend
            response.scene_version = snapshot.version
            response.reset_generation = snapshot.reset_generation
            response.planning_time_sec = float(time.monotonic() - started)
            response.timed_trajectory = True
            response.waypoint_count = int(result.waypoint_count)
            response.path_length = float(result.path_length)
            response.min_sampled_clearance_m = float(result.min_sampled_clearance_m)
            response.geometric_path = [float(v) for q in result.geometric_path for v in q]
            return response
        except Exception as exc:  # noqa: BLE001
            response.success = False
            response.message = f"planning service failure: {type(exc).__name__}: {exc}"
            response.failure_reason = self._failure_reason_from_exception(exc)
            response.scene_version = self.scene.version
            return response
        finally:
            self._release_planner()

    # ------------------------------------------------------------------ scene
    def _handle_update_planning_scene(self, request: Any, response: Any) -> Any:
        try:
            raw = str(request.scene_graph_json)
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError as exc:
                response.success = False
                response.message = f"invalid scene JSON: {exc}"
                response.scene_version = self.scene.version
                return response
            if isinstance(payload, list):
                payload = {"objects": payload}
            if not isinstance(payload, dict):
                response.success = False
                response.message = "scene JSON must be an object or object list"
                response.scene_version = self.scene.version
                return response
            if str(payload.get("source_mode", "")) == "offline_artifact_replay":
                response.success = False
                response.message = (
                    "offline artifact replay collision scenes are not accepted as an "
                    "authoritative live planning scene"
                )
                response.scene_version = self.scene.version
                return response
            with self._scene_lock:
                result = self.scene.update_payload(
                    payload, remove_missing=bool(request.remove_missing)
                )
            response.success = bool(result.success)
            response.message = result.message
            response.scene_version = int(result.scene_version)
            return response
        except Exception as exc:  # noqa: BLE001
            response.success = False
            response.message = f"scene update failed: {type(exc).__name__}: {exc}"
            response.scene_version = self.scene.version
            return response

    def _spin_io_executor(self) -> None:
        try:
            self._io_executor.spin()
        except Exception:  # noqa: BLE001
            pass

    def shutdown(self) -> None:
        try:
            self._io_executor.shutdown(timeout_sec=1.0)
        except Exception:  # noqa: BLE001
            pass
        try:
            if self._io_thread.is_alive():
                self._io_thread.join(timeout=2.0)
        except Exception:  # noqa: BLE001
            pass
        try:
            self.io_node.destroy_node()
        except Exception:  # noqa: BLE001
            pass
        self.get_logger().info("motion_service_node shutting down")


def main(args: list[str] | None = None) -> None:
    stop_event = threading.Event()

    def _request_stop(_signum: int, _frame: Any) -> None:
        stop_event.set()

    rclpy.init(args=args)
    signal.signal(signal.SIGINT, _request_stop)
    signal.signal(signal.SIGTERM, _request_stop)
    node: MotionServiceNode | None = None
    executor: MultiThreadedExecutor | None = None
    spin_thread: threading.Thread | None = None
    try:
        node = MotionServiceNode()
        executor = MultiThreadedExecutor(num_threads=4)
        executor.add_node(node)

        def _spin_executor() -> None:
            try:
                executor.spin()
            except Exception:  # noqa: BLE001
                pass

        spin_thread = threading.Thread(
            target=_spin_executor, name="motion_service_ros_spin", daemon=True
        )
        spin_thread.start()
        while rclpy.ok() and not stop_event.wait(0.1):
            pass
    except KeyboardInterrupt:
        pass
    finally:
        # Launch may deliver SIGINT both to the process group and by
        # forwarding from the parent; ignore duplicate SIGINT during cleanup.
        try:
            signal.signal(signal.SIGINT, signal.SIG_IGN)
        except Exception:  # noqa: BLE001
            pass
        if executor is not None:
            try:
                executor.shutdown(timeout_sec=2.0)
            except Exception:  # noqa: BLE001
                pass
        if spin_thread is not None:
            spin_thread.join(timeout=2.0)
        if node is not None:
            try:
                node.shutdown()
            except Exception:  # noqa: BLE001
                pass
        if node is not None:
            try:
                node.destroy_node()
            except Exception:  # noqa: BLE001
                pass
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
