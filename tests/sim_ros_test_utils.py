"""Shared ROS 2 simulation-node test harness utilities."""

from __future__ import annotations

import os
import signal
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest

os.environ["ROS_DOMAIN_ID"] = "77"

# Keep unit-test collection independent of a built ROS workspace and optional
# integration dependencies; integration suites are skipped until these exist.
pytest.importorskip("rclpy")
pytest.importorskip("control_msgs.action")
pytest.importorskip("embodied_interfaces.srv")

import numpy as np
import rclpy
from control_msgs.action import FollowJointTrajectory, GripperCommand
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

from embodied_interfaces.srv import ResetSafety, ResetScenario, TriggerEstop

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT / "artifacts/simulation/ros_integration"
JOINT_NAMES = [f"panda_joint{i}" for i in range(1, 8)]
HOME = [0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853]


def make_goal(
    target: list[float] | np.ndarray,
    duration_s: float,
    joint_names: list[str] | None = None,
) -> FollowJointTrajectory.Goal:
    from builtin_interfaces.msg import Duration
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

    goal = FollowJointTrajectory.Goal()
    trajectory = JointTrajectory()
    trajectory.joint_names = list(joint_names or JOINT_NAMES)
    point = JointTrajectoryPoint()
    point.positions = [float(v) for v in target]
    seconds = int(duration_s)
    point.time_from_start = Duration(sec=seconds, nanosec=int(round((duration_s - seconds) * 1e9)))
    trajectory.points = [point]
    goal.trajectory = trajectory
    return goal


class SimNodeHarness:
    """Launch sim_node through the package launch file and provide action/service helpers."""

    def __init__(
        self,
        *,
        scenario: str = "basic_pick_place",
        seed: int = 1001,
        eval_mode: bool = False,
        camera_rate: float = 0.0,
        camera_width: int = 640,
        camera_height: int = 480,
        rtf: float = 1.0,
        log_name: str = "sim_node",
    ) -> None:
        self.scenario = scenario
        self.seed = seed
        self.eval_mode = eval_mode
        self.camera_rate = camera_rate
        self.camera_width = camera_width
        self.camera_height = camera_height
        self.rtf = rtf
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        self.log_path = ARTIFACT_DIR / f"{log_name}.log"
        self.log_handle: Any = None
        self.process: subprocess.Popen[str] | None = None
        self.initialized_rclpy = False
        self.node: Node | None = None
        self.arm_client: ActionClient | None = None
        self.gripper_client: ActionClient | None = None
        self.reset_client: Any = None
        self.estop_client: Any = None
        self.reset_safety_client: Any = None

    def start(self, timeout_s: float = 25.0) -> None:
        if not rclpy.ok():
            rclpy.init()
            self.initialized_rclpy = True
        self.node = Node(f"sim_test_client_{os.getpid()}")
        self.arm_client = ActionClient(
            self.node, FollowJointTrajectory, "/arm_controller/follow_joint_trajectory"
        )
        self.gripper_client = ActionClient(
            self.node, GripperCommand, "/gripper_controller/gripper_cmd"
        )
        self.reset_client = self.node.create_client(ResetScenario, "/sim/reset_scenario")
        self.estop_client = self.node.create_client(TriggerEstop, "/safety/trigger_estop")
        self.reset_safety_client = self.node.create_client(ResetSafety, "/safety/reset")
        self.log_handle = self.log_path.open("w", encoding="utf-8")
        command = (
            "source scripts/env.sh && exec ros2 launch embodied_bringup sim.launch.py "
            f"scenario:={self.scenario} seed:={self.seed} headless:=true viewer:=false "
            f"eval_mode:={'true' if self.eval_mode else 'false'} rtf:={self.rtf} "
            f"camera_rate:={self.camera_rate} camera_width:={self.camera_width} "
            f"camera_height:={self.camera_height}"
        )
        self.process = subprocess.Popen(
            ["bash", "-lc", command],
            cwd=str(ROOT),
            stdout=self.log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(
                    f"sim_node launch exited early code={self.process.returncode}; "
                    f"log:\n{self.log_path.read_text(encoding='utf-8')}"
                )
            rclpy.spin_once(self.node, timeout_sec=0.05)
            if (
                self.reset_client.service_is_ready()
                and self.arm_client.server_is_ready()
                and self.gripper_client.server_is_ready()
                and self.estop_client.service_is_ready()
                and self.reset_safety_client.service_is_ready()
            ):
                return
        raise TimeoutError(f"sim_node did not become ready; log:\n{self.log_path.read_text()}")

    def spin_for(self, seconds: float) -> None:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            rclpy.spin_once(self.node, timeout_sec=0.02)

    def wait_until(self, predicate: Any, timeout_s: float, description: str) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            rclpy.spin_once(self.node, timeout_sec=0.02)
            if predicate():
                return
        raise TimeoutError(f"timed out waiting for {description}")

    def call_service(self, client: Any, request: Any, timeout_s: float = 10.0) -> Any:
        future = client.call_async(request)
        self.wait_until(lambda: future.done(), timeout_s, f"service {client.srv_name}")
        return future.result()

    def reset_scenario(
        self,
        scenario: str | None = None,
        seed: int = 1001,
        enable_eval_mode: bool | None = None,
    ) -> Any:
        request = ResetScenario.Request()
        request.scenario_id = scenario or self.scenario
        request.seed = int(seed)
        request.enable_eval_mode = self.eval_mode if enable_eval_mode is None else enable_eval_mode
        return self.call_service(self.reset_client, request, timeout_s=20.0)

    def trigger_estop(self, reason: str = "test") -> Any:
        request = TriggerEstop.Request()
        request.reason = reason
        return self.call_service(self.estop_client, request)

    def reset_safety(self, reason: str = "test") -> Any:
        request = ResetSafety.Request()
        request.reason = reason
        return self.call_service(self.reset_safety_client, request)

    def recover_nominal(self) -> None:
        response = self.reset_scenario(self.scenario, self.seed)
        if not response.success:
            raise AssertionError(f"reset failed: {response.message}")
        self.spin_for(0.15)
        safety_resp = self.reset_safety("test recovery")
        if not safety_resp.success:
            safety_msgs = []
            from embodied_interfaces.msg import SafetyStatus

            qos = QoSProfile(
                depth=1,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
            )
            sub = self.node.create_subscription(
                SafetyStatus, "/safety/status", safety_msgs.append, qos
            )
            self.spin_for(0.2)
            self.node.destroy_subscription(sub)
            raise AssertionError(
                f"{safety_resp.message}; safety_status={safety_msgs[-1] if safety_msgs else None}"
            )

    def send_goal(
        self,
        client: ActionClient,
        goal: Any,
        *,
        feedback_callback: Any = None,
        timeout_s: float = 15.0,
    ) -> tuple[Any, Any, float]:
        started = time.monotonic()
        send_future = client.send_goal_async(goal, feedback_callback=feedback_callback)
        self.wait_until(lambda: send_future.done(), 5.0, "goal acceptance")
        goal_handle = send_future.result()
        if not goal_handle.accepted:
            return goal_handle, None, time.monotonic() - started
        result_future = goal_handle.get_result_async()
        self.wait_until(lambda: result_future.done(), timeout_s, "action result")
        return goal_handle, result_future.result(), time.monotonic() - started

    def send_arm(
        self,
        target: list[float] | np.ndarray,
        duration_s: float,
        *,
        joint_names: list[str] | None = None,
        feedback_callback: Any = None,
        timeout_s: float = 15.0,
    ) -> tuple[Any, Any, float]:
        assert self.arm_client is not None
        return self.send_goal(
            self.arm_client,
            make_goal(target, duration_s, joint_names),
            feedback_callback=feedback_callback,
            timeout_s=timeout_s,
        )

    def send_gripper(
        self, position: float, max_effort: float = 0.0, *, timeout_s: float = 15.0
    ) -> tuple[Any, Any, float]:
        assert self.gripper_client is not None
        goal = GripperCommand.Goal()
        goal.command.position = float(position)
        goal.command.max_effort = float(max_effort)
        return self.send_goal(self.gripper_client, goal, timeout_s=timeout_s)

    def stop(self) -> None:
        if self.node is not None:
            try:
                self.node.destroy_node()
            except Exception:  # noqa: BLE001
                pass
            self.node = None
        if self.initialized_rclpy and rclpy.ok():
            try:
                rclpy.shutdown()
            except Exception:  # noqa: BLE001
                pass
        if self.process is not None and self.process.poll() is None:
            try:
                os.killpg(os.getpgid(self.process.pid), signal.SIGINT)
            except ProcessLookupError:
                pass
            try:
                self.process.wait(timeout=8.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(self.process.pid), signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    self.process.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    os.killpg(os.getpgid(self.process.pid), signal.SIGKILL)
                    self.process.wait(timeout=3.0)
        if self.log_handle is not None:
            self.log_handle.close()

    def log_text(self) -> str:
        return self.log_path.read_text(encoding="utf-8") if self.log_path.is_file() else ""
