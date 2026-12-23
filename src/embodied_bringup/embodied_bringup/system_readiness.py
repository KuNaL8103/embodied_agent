"""Readiness probe for the unified full-system bringup.

The probe waits until the simulation, safety monitor, motion services,
perception, scene understanding, manipulation skills, symbolic planner and
executive action interfaces are available and the safety state is nominal.
It then publishes a latched ``/system/ready`` flag and a structured JSON
status.  It never exposes privileged evaluation interfaces or sends
instructions itself.
"""

from __future__ import annotations

import json
import signal
import threading
import time
from typing import Any

SYSTEM_READY_TOPIC = "/system/ready"
SYSTEM_STATUS_TOPIC = "/system/readiness_status"

REQUIRED_ACTIONS = (
    "/perception/detect",
    "/scene/update",
    "/skills/execute",
    "/planner/plan_task",
    "/executive/execute_instruction",
)
REQUIRED_SERVICES = (
    "/motion/solve_ik",
    "/motion/update_planning_scene",
    "/scene/get_graph",
    "/skills/get_state",
    "/bt/snapshot",
)


class SystemReadinessNode:
    def __init__(self, parameter_overrides: dict[str, Any] | None = None) -> None:
        from rclpy.action import ActionClient
        from rclpy.node import Node
        from rclpy.parameter import Parameter
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
        from std_msgs.msg import Bool, String

        from embodied_interfaces.action import (
            DetectObjects,
            ExecuteInstruction,
            ExecuteSkill,
            PlanTask,
            UpdateScene,
        )
        from embodied_interfaces.msg import SafetyStatus
        from embodied_interfaces.srv import (
            GetBehaviorTreeSnapshot,
            GetSceneGraph,
            GetSkillState,
            SolveIK,
            UpdatePlanningScene,
        )

        overrides = [
            Parameter(str(name), value=value)
            for name, value in sorted((parameter_overrides or {}).items())
        ]
        self.node = Node("system_readiness_node", parameter_overrides=overrides)
        self.node.declare_parameter("readiness_timeout_s", 120.0)
        self.node.declare_parameter("settle_s", 1.5)
        self.node.declare_parameter("publish_period_s", 1.0)
        self.readiness_timeout_s = float(self.node.get_parameter("readiness_timeout_s").value)
        self.settle_s = float(self.node.get_parameter("settle_s").value)
        self.publish_period_s = max(0.1, float(self.node.get_parameter("publish_period_s").value))
        self.log = self.node.get_logger()
        self._started = time.monotonic()
        self._ready_since: float | None = None
        self._ready = False
        self._last_publish = 0.0
        self._last_status: dict[str, Any] = {}
        self._shutdown = threading.Event()

        latched = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self._ready_pub = self.node.create_publisher(Bool, SYSTEM_READY_TOPIC, latched)
        self._status_pub = self.node.create_publisher(String, SYSTEM_STATUS_TOPIC, latched)

        self.latest_safety: Any = None
        self.latest_monitor: Any = None
        self.joint_states_received = 0
        self.node.create_subscription(
            SafetyStatus,
            "/safety/status",
            lambda msg: setattr(self, "latest_safety", msg),
            latched,
        )
        self.node.create_subscription(
            SafetyStatus,
            "/safety/monitor_status",
            lambda msg: setattr(self, "latest_monitor", msg),
            latched,
        )
        from sensor_msgs.msg import JointState

        sensor_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=20,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        self.node.create_subscription(JointState, "/joint_states", self._on_joint_state, sensor_qos)
        service_types = {
            "/motion/solve_ik": SolveIK,
            "/motion/update_planning_scene": UpdatePlanningScene,
            "/scene/get_graph": GetSceneGraph,
            "/skills/get_state": GetSkillState,
            "/bt/snapshot": GetBehaviorTreeSnapshot,
        }
        self.service_clients = {
            name: self.node.create_client(service_types[name], name) for name in REQUIRED_SERVICES
        }
        action_types = {
            "/perception/detect": DetectObjects,
            "/scene/update": UpdateScene,
            "/skills/execute": ExecuteSkill,
            "/planner/plan_task": PlanTask,
            "/executive/execute_instruction": ExecuteInstruction,
        }
        self.action_clients = {
            name: ActionClient(self.node, action_types[name], name) for name in REQUIRED_ACTIONS
        }

    def _on_joint_state(self, _message: Any) -> None:
        self.joint_states_received += 1

    def _snapshot(self) -> dict[str, Any]:
        actions = {
            name: bool(client.server_is_ready()) for name, client in self.action_clients.items()
        }
        services = {
            name: bool(client.service_is_ready()) for name, client in self.service_clients.items()
        }
        safety_state = str(getattr(self.latest_safety, "state", "UNKNOWN") or "UNKNOWN")
        monitor_state = str(getattr(self.latest_monitor, "state", "UNKNOWN") or "UNKNOWN")
        safety_ok = safety_state == "NOMINAL" and not bool(
            getattr(self.latest_safety, "estop_engaged", False)
        )
        monitor_ok = monitor_state in ("NOMINAL", "WARNING") and not bool(
            getattr(self.latest_monitor, "estop_engaged", False)
        )
        joint_ok = self.joint_states_received > 0
        ready_now = (
            all(actions.values())
            and all(services.values())
            and safety_ok
            and monitor_ok
            and joint_ok
        )
        now = time.monotonic()
        if ready_now:
            if self._ready_since is None:
                self._ready_since = now
        else:
            self._ready_since = None
        settled = self._ready_since is not None and (now - self._ready_since) >= self.settle_s
        if settled and not self._ready:
            self._ready = True
            self.log.info(
                "SYSTEM_READY: all required action/service interfaces available and safety nominal"
            )
        elif self._ready and not ready_now:
            self._ready = False
            self.log.warning("SYSTEM_NOT_READY: a required interface or safety stream degraded")
        elapsed = max(0.0, now - self._started)
        timed_out = elapsed > self.readiness_timeout_s
        return {
            "ready": bool(self._ready),
            "ready_now": bool(ready_now),
            "settled": bool(settled),
            "elapsed_s": round(elapsed, 3),
            "readiness_timeout_s": self.readiness_timeout_s,
            "timed_out": bool(timed_out and not self._ready),
            "actions": actions,
            "services": services,
            "safety_state": safety_state,
            "safety_ok": bool(safety_ok),
            "monitor_state": monitor_state,
            "monitor_ok": bool(monitor_ok),
            "joint_states_received": int(self.joint_states_received),
            "eval_mode_notes": (
                "normal bringup defaults to eval_mode=false; privileged evaluation services "
                "are not checked or required by this readiness probe"
            ),
        }

    def _publish(self, status: dict[str, Any]) -> None:
        from std_msgs.msg import Bool, String

        ready_msg = Bool()
        ready_msg.data = bool(status["ready"])
        self._ready_pub.publish(ready_msg)
        status_msg = String()
        status_msg.data = json.dumps(status, sort_keys=True)
        self._status_pub.publish(status_msg)
        self._last_publish = time.monotonic()
        self._last_status = dict(status)

    def tick(self) -> dict[str, Any]:
        status = self._snapshot()
        now = time.monotonic()
        changed = status["ready"] != self._last_status.get("ready")
        if changed or self._last_status == {} or now - self._last_publish >= self.publish_period_s:
            self._publish(status)
        return status

    def destroy(self) -> None:
        self._shutdown.set()
        try:
            self.node.destroy_node()
        except Exception:  # noqa: BLE001
            pass


def main(args: list[str] | None = None) -> int:
    import rclpy
    from rclpy.executors import SingleThreadedExecutor

    stop_event = threading.Event()

    def _request_stop(_signum: Any, _frame: Any) -> None:
        stop_event.set()

    rclpy.init(args=args)
    signal.signal(signal.SIGINT, _request_stop)
    signal.signal(signal.SIGTERM, _request_stop)
    node: SystemReadinessNode | None = None
    executor: SingleThreadedExecutor | None = None
    try:
        node = SystemReadinessNode()
        executor = SingleThreadedExecutor()
        executor.add_node(node.node)
        while rclpy.ok() and not stop_event.is_set():
            executor.spin_once(timeout_sec=0.1)
            if node is not None:
                node.tick()
    except KeyboardInterrupt:
        pass
    finally:
        if executor is not None:
            try:
                executor.shutdown(timeout_sec=1.0)
            except Exception:  # noqa: BLE001
                pass
        if node is not None:
            node.destroy()
        try:
            rclpy.shutdown()
        except Exception:  # noqa: BLE001
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
