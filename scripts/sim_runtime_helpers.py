"""Shared ROS 2 process/action/client helpers for simulation measurement and demos."""

from __future__ import annotations

import os
import signal
import subprocess
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("ROS_DOMAIN_ID", "78")

import rclpy
from control_msgs.action import FollowJointTrajectory, GripperCommand
from rclpy.action import ActionClient
from rclpy.node import Node

from embodied_interfaces.srv import ResetSafety, ResetScenario, TriggerEstop

ROOT = Path(__file__).resolve().parents[1]
JOINT_NAMES = [f"panda_joint{i}" for i in range(1, 8)]
HOME = [0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853]


def make_goal(target: list[float], duration_s: float) -> Any:
    from builtin_interfaces.msg import Duration
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

    goal = FollowJointTrajectory.Goal()
    trajectory = JointTrajectory()
    trajectory.joint_names = list(JOINT_NAMES)
    point = JointTrajectoryPoint()
    point.positions = [float(v) for v in target]
    seconds = int(duration_s)
    point.time_from_start = Duration(sec=seconds, nanosec=int(round((duration_s - seconds) * 1e9)))
    trajectory.points = [point]
    goal.trajectory = trajectory
    return goal


class RosSimLauncher:
    """Launch the real sim_node with bounded startup/shutdown and rclpy helpers."""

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
        log_path: Path | None = None,
        node_name: str = "sim_script_client",
    ) -> None:
        self.scenario = scenario
        self.seed = seed
        self.eval_mode = eval_mode
        self.camera_rate = camera_rate
        self.camera_width = camera_width
        self.camera_height = camera_height
        self.rtf = rtf
        self.log_path = log_path or (ROOT / "artifacts/simulation/scripts/sim_node.log")
        self.node_name = node_name
        self.log_handle: Any = None
        self.process: subprocess.Popen[str] | None = None
        self.node: Node | None = None
        self.arm_client: ActionClient | None = None
        self.gripper_client: ActionClient | None = None
        self.reset_client: Any = None
        self.estop_client: Any = None
        self.reset_safety_client: Any = None
        self._rclpy_owner = False

    def __enter__(self) -> RosSimLauncher:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    def start(self, timeout_s: float = 25.0) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        if not rclpy.ok():
            rclpy.init()
            self._rclpy_owner = True
        self.node = Node(self.node_name)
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
        env = dict(os.environ)
        env["ROS_DOMAIN_ID"] = os.environ.get("ROS_DOMAIN_ID", "78")
        self.process = subprocess.Popen(
            ["bash", "-lc", command],
            cwd=str(ROOT),
            env=env,
            stdout=self.log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(
                    f"sim_node launch exited early ({self.process.returncode}); see {self.log_path}"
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
        raise TimeoutError(f"sim_node not ready within {timeout_s}s; see {self.log_path}")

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
        self.wait_until(lambda: future.done(), timeout_s, "service response")
        return future.result()

    def reset_scenario(self, scenario: str | None = None, seed: int | None = None) -> Any:
        request = ResetScenario.Request()
        request.scenario_id = scenario or self.scenario
        request.seed = int(self.seed if seed is None else seed)
        request.enable_eval_mode = self.eval_mode
        return self.call_service(self.reset_client, request, timeout_s=20.0)

    def trigger_estop(self, reason: str) -> Any:
        request = TriggerEstop.Request()
        request.reason = reason
        return self.call_service(self.estop_client, request)

    def reset_safety(self, reason: str) -> Any:
        request = ResetSafety.Request()
        request.reason = reason
        return self.call_service(self.reset_safety_client, request)

    def send_arm(
        self,
        target: list[float],
        duration_s: float,
        *,
        feedback_callback: Any = None,
        timeout_s: float = 15.0,
    ) -> tuple[Any, Any, float]:
        send_future = self.arm_client.send_goal_async(
            make_goal(target, duration_s), feedback_callback=feedback_callback
        )
        self.wait_until(lambda: send_future.done(), 5.0, "goal acceptance")
        handle = send_future.result()
        if not handle.accepted:
            return handle, None, 0.0
        result_future = handle.get_result_async()
        self.wait_until(lambda: result_future.done(), timeout_s, "arm result")
        return handle, result_future.result(), 0.0

    def send_gripper(
        self, position: float, max_effort: float = 0.0, timeout_s: float = 15.0
    ) -> Any:
        goal = GripperCommand.Goal()
        goal.command.position = float(position)
        goal.command.max_effort = float(max_effort)
        send_future = self.gripper_client.send_goal_async(goal)
        self.wait_until(lambda: send_future.done(), 5.0, "gripper acceptance")
        handle = send_future.result()
        if not handle.accepted:
            return None
        result_future = handle.get_result_async()
        self.wait_until(lambda: result_future.done(), timeout_s, "gripper result")
        return result_future.result()

    def sim_node_pid(self) -> int | None:
        if self.process is None:
            return None
        try:
            import psutil

            parent = psutil.Process(self.process.pid)
            for child in parent.children(recursive=True):
                if "sim_node" in " ".join(child.cmdline()):
                    return child.pid
            if "sim_node" in " ".join(parent.cmdline()):
                return parent.pid
        except Exception:  # noqa: BLE001
            return None
        return None

    def stop(self) -> int | None:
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
        return_code = self.process.returncode if self.process is not None else None
        if self.node is not None:
            try:
                self.node.destroy_node()
            except Exception:  # noqa: BLE001
                pass
            self.node = None
        if self._rclpy_owner and rclpy.ok():
            try:
                rclpy.shutdown()
            except Exception:  # noqa: BLE001
                pass
        if self.log_handle is not None:
            self.log_handle.close()
        return return_code
