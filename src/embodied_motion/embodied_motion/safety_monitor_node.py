"""Independent ROS 2 safety-monitor process observing legitimate robot interfaces."""

from __future__ import annotations

import os
import signal
import threading
import time
from pathlib import Path
from typing import Any

import rclpy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState

from embodied_interfaces.msg import SafetyStatus
from embodied_interfaces.srv import TriggerEstop
from embodied_sim.configuration import load_robot_config

from .configuration import load_safety_config
from .safety_monitor import SafetyMonitorCore


def _stamp_seconds(stamp: Any) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


class SafetyMonitorNode(Node):
    def __init__(self) -> None:
        super().__init__("safety_monitor_node")
        self.declare_parameter("config_dir", "")
        self.declare_parameter("safety_config", "")
        self.declare_parameter("clock_topic", "")
        self.declare_parameter("joint_states_topic", "")
        self.declare_parameter("safety_status_topic", "")
        self.declare_parameter("diagnostics_topic", "")
        self.declare_parameter("trigger_estop_service", "")
        self.declare_parameter("monitor_status_topic", "")
        self.declare_parameter("monitor_diagnostics_topic", "")
        config_dir_raw = str(self.get_parameter("config_dir").value or "")
        config_dir = config_dir_raw or None
        safety_config_raw = str(self.get_parameter("safety_config").value or "")
        self.robot_cfg = load_robot_config(Path(config_dir) if config_dir else None)
        self.cfg = load_safety_config(
            Path(config_dir) if config_dir else None,
            config_file=safety_config_raw or None,
        )
        from dataclasses import replace

        topic_overrides = {
            "clock": str(self.get_parameter("clock_topic").value or ""),
            "joint_states": str(self.get_parameter("joint_states_topic").value or ""),
            "safety_status": str(self.get_parameter("safety_status_topic").value or ""),
            "diagnostics": str(self.get_parameter("diagnostics_topic").value or ""),
            "monitor_status": str(self.get_parameter("monitor_status_topic").value or ""),
            "monitor_diagnostics": str(self.get_parameter("monitor_diagnostics_topic").value or ""),
        }
        topics = replace(
            self.cfg.topics,
            **{key: value for key, value in topic_overrides.items() if value},
        )
        estop_override = str(self.get_parameter("trigger_estop_service").value or "")
        self.cfg = replace(
            self.cfg,
            topics=topics,
            trigger_estop_service=estop_override or self.cfg.trigger_estop_service,
        )
        self.core = SafetyMonitorCore(self.robot_cfg, self.cfg, config_dir=config_dir)
        self._estop_client = self.create_client(TriggerEstop, self.cfg.trigger_estop_service)
        self._estop_future: Any = None
        self._last_estop_request_wall: float | None = None
        self._last_estop_request_attempt_wall: float | None = None
        self._last_estop_latency_s: float | None = None
        self._last_detection_to_request_s: float | None = None
        self._estop_requests_sent = 0
        self._estop_responses_ok = 0
        self._estop_service_unavailable_count = 0
        self._last_published_signature: tuple[Any, ...] | None = None
        self._last_publish_wall = 0.0
        self._last_diag_publish_wall = 0.0
        self._last_status_state = "NOMINAL"
        self._last_estop_observed_wall: float | None = None
        self._last_evaluation_wall: float | None = None
        qos_sensor = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        qos_latched = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.create_subscription(
            Clock,
            self.cfg.topics.clock,
            self._on_clock,
            qos_sensor,
        )
        self.create_subscription(
            JointState,
            self.cfg.topics.joint_states,
            self._on_joint_state,
            qos_sensor,
        )
        self.create_subscription(
            SafetyStatus,
            self.cfg.topics.safety_status,
            self._on_safety,
            qos_latched,
        )
        self.create_subscription(
            DiagnosticArray,
            self.cfg.topics.diagnostics,
            self._on_diagnostics,
            QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE),
        )
        self._status_pub = self.create_publisher(
            SafetyStatus, self.cfg.topics.monitor_status, qos_latched
        )
        self._diag_pub = self.create_publisher(
            DiagnosticArray, self.cfg.topics.monitor_diagnostics, 10
        )
        self._timer = self.create_timer(self.cfg.evaluation_period_s, self._evaluate_and_act)
        self.get_logger().info(
            "safety_monitor_node started: observing "
            f"{self.cfg.topics.joint_states}, {self.cfg.topics.clock}, "
            f"{self.cfg.topics.safety_status}, {self.cfg.topics.diagnostics}; "
            f"estop service {self.cfg.trigger_estop_service}"
        )

    # --------------------------------------------------------------- callbacks
    def _on_clock(self, msg: Clock) -> None:
        self.core.on_clock(_stamp_seconds(msg.clock), time.monotonic())

    def _on_joint_state(self, msg: JointState) -> None:
        stamp = _stamp_seconds(msg.header.stamp)
        self.core.on_joint_state(
            list(msg.name),
            list(msg.position),
            list(msg.velocity),
            stamp_sim_s=stamp if stamp > 0.0 else None,
            wall_time_s=time.monotonic(),
        )

    def _on_safety(self, msg: SafetyStatus) -> None:
        now = time.monotonic()
        stamp = _stamp_seconds(msg.stamp) if hasattr(msg, "stamp") else 0.0
        state = str(msg.state)
        estop = bool(msg.estop_engaged) or state == "ESTOP"
        if estop and not self.core.last_evaluation:
            self._last_estop_observed_wall = now
        self.core.on_safety_status(
            state,
            estop,
            [str(v) for v in msg.active_faults],
            message=str(msg.message),
            wall_time_s=now,
            stamp_sim_s=stamp if stamp > 0.0 else None,
        )
        if estop:
            self._last_estop_observed_wall = now

    def _on_diagnostics(self, msg: DiagnosticArray) -> None:
        values: dict[str, dict[str, str]] = {}
        for status in msg.status:
            values[str(status.name)] = {str(kv.key): str(kv.value) for kv in status.values}
        stamp = _stamp_seconds(msg.header.stamp) if hasattr(msg, "header") else 0.0
        self.core.on_diagnostics(
            values,
            wall_time_s=time.monotonic(),
            stamp_sim_s=stamp if stamp > 0.0 else None,
        )

    # ---------------------------------------------------------------- control
    def _evaluate_and_act(self) -> None:
        now = time.monotonic()
        last_evaluation = self._last_evaluation_wall
        self._last_evaluation_wall = now
        scheduling_gap_s = 0.0 if last_evaluation is None else max(0.0, now - last_evaluation)
        evaluation = self.core.evaluate(now, scheduling_gap_s=scheduling_gap_s)
        gap_threshold_s = max(0.25, 5.0 * float(self.cfg.evaluation_period_s))
        if scheduling_gap_s > gap_threshold_s:
            self.get_logger().warning(
                "safety monitor scheduling gap observed: "
                f"{scheduling_gap_s:.3f} s; safety timers unchanged"
            )
        self._last_status_state = evaluation.state
        if evaluation.estop_required:
            can_attempt = (
                self._last_estop_request_attempt_wall is None
                or now - self._last_estop_request_attempt_wall >= self.cfg.estop_retry_interval_s
            )
            if can_attempt and (self._estop_future is None or self._estop_future.done()):
                self._send_estop_request(now, evaluation.estop_reason)
        self._publish_statuses(now, evaluation)

    def _send_estop_request(self, now: float, reason: str) -> None:
        self._last_estop_request_attempt_wall = now
        if not self._estop_client.service_is_ready():
            self._estop_service_unavailable_count += 1
            return
        request = TriggerEstop.Request()
        request.reason = f"independent safety monitor: {reason or 'safety violation'}"
        reset_count = self.core.safety_reset_count
        if reset_count is not None:
            request.enforce_safety_reset_count = True
            request.expected_safety_reset_count = int(reset_count)
        if self._last_estop_request_wall is None:
            self._last_estop_request_wall = now
            first_observed = self.core.fault_first_observed_wall_s
            if first_observed is not None:
                self._last_detection_to_request_s = max(0.0, now - first_observed)
        future = self._estop_client.call_async(request)
        self._estop_future = future
        self._estop_requests_sent += 1
        future.add_done_callback(self._on_estop_response)

    def _on_estop_response(self, future: Any) -> None:
        now = time.monotonic()
        try:
            response = future.result()
            if bool(response.success):
                self._estop_responses_ok += 1
                if self._last_estop_request_wall is not None:
                    self._last_estop_latency_s = max(0.0, now - self._last_estop_request_wall)
            else:
                self.get_logger().warning(
                    f"simulator rejected independent e-stop request: {response.message}"
                )
        except Exception as exc:  # noqa: BLE001
            self._estop_service_unavailable_count += 1
            self.get_logger().warning(f"e-stop request failed: {type(exc).__name__}: {exc}")

    def _publish_statuses(self, now: float, evaluation: Any) -> None:
        period = 1.0 / max(self.cfg.monitor_publish_rate_hz, 0.1)
        signature = (
            evaluation.state,
            evaluation.estop_required,
            evaluation.sim_estop_engaged,
            evaluation.active_faults,
            evaluation.warnings,
            evaluation.estop_reason,
        )
        if signature != self._last_published_signature or now - self._last_publish_wall >= period:
            status = SafetyStatus()
            stamp = self.get_clock().now().to_msg()
            status.stamp = stamp
            status.state = evaluation.state
            status.estop_engaged = bool(evaluation.sim_estop_engaged or evaluation.estop_required)
            status.active_faults = list(evaluation.active_faults)
            message = (
                f"monitor state={evaluation.state}; "
                f"sim_estop={evaluation.sim_estop_engaged}; "
                f"estop_required={evaluation.estop_required}; "
                f"warnings={','.join(evaluation.warnings) or 'none'}"
            )
            if evaluation.estop_reason:
                message += f"; reason={evaluation.estop_reason}"
            if evaluation.sim_estop_engaged:
                message += "; note=simulator is authoritative safety latch owner"
            status.message = message
            self._status_pub.publish(status)
            self._last_published_signature = signature
            self._last_publish_wall = now
        diag_period = 1.0 / max(self.cfg.monitor_diagnostics_rate_hz, 0.1)
        if now - self._last_diag_publish_wall >= diag_period:
            array = DiagnosticArray()
            array.header.stamp = self.get_clock().now().to_msg()
            item = DiagnosticStatus()
            item.name = "safety_monitor"
            item.hardware_id = "independent_safety_monitor"
            level = 0
            if evaluation.state == "WARNING":
                level = 1
            elif evaluation.state in ("FAULT", "ESTOP"):
                level = 2
            item.level = bytes([level])
            item.message = f"state={evaluation.state}"
            values = {
                "state": evaluation.state,
                "estop_required": str(evaluation.estop_required).lower(),
                "sim_estop_engaged": str(evaluation.sim_estop_engaged).lower(),
                "active_faults": ",".join(evaluation.active_faults),
                "warnings": ",".join(evaluation.warnings),
                "active_conditions": ",".join(evaluation.active_conditions),
                "estop_requests_sent": str(self._estop_requests_sent),
                "estop_responses_ok": str(self._estop_responses_ok),
                "estop_service_unavailable_count": str(self._estop_service_unavailable_count),
                "last_detection_to_request_s": str(
                    self._last_detection_to_request_s
                    if self._last_detection_to_request_s is not None
                    else ""
                ),
                "last_estop_response_latency_s": str(
                    self._last_estop_latency_s if self._last_estop_latency_s is not None else ""
                ),
                "simulator_authoritative_state": self._last_status_state,
            }
            values.update({k: str(v) for k, v in evaluation.metrics.items()})
            item.values = [KeyValue(key=str(k), value=str(v)) for k, v in sorted(values.items())]
            array.status.append(item)
            self._diag_pub.publish(array)
            self._last_diag_publish_wall = now

    def shutdown(self) -> None:
        try:
            self._timer.cancel()
        except Exception:  # noqa: BLE001
            pass
        self._estop_future = None
        self.get_logger().info("safety_monitor_node shut down")


def _configure_safety_core_affinity() -> dict[str, Any]:
    """Mirror sim_node's dedicated safety CPU placement without importing its runtime.

    Both processes choose the lowest available logical CPU when at least eight
    CPUs are available, tying physics/state publishing and the independent
    monitor to the same virtual CPU so host scheduling pauses affect both.
    """
    report: dict[str, Any] = {"enabled": False, "safety_cpu": None}
    disabled = os.environ.get("EMBODIED_DISABLE_SAFETY_CORE_PLACEMENT", "").strip().lower()
    requested = os.environ.get("EMBODIED_SAFETY_CPU", "").strip().lower()
    if disabled in ("1", "true", "yes") or requested in ("disabled", "off", "false", "none"):
        report["reason"] = "disabled by EMBODIED_DISABLE_SAFETY_CORE_PLACEMENT"
        return report
    try:
        cpus = sorted(int(value) for value in os.sched_getaffinity(0))
    except Exception as exc:  # noqa: BLE001
        report["reason"] = f"{type(exc).__name__}: {exc}"
        return report
    if len(cpus) < 8:
        report["reason"] = "fewer than eight logical CPUs available"
        return report
    safety_cpu = cpus[0]
    if requested not in ("", "auto"):
        try:
            candidate = int(requested)
        except ValueError:
            candidate = -1
        if candidate not in cpus:
            report["reason"] = f"EMBODIED_SAFETY_CPU={requested!r} is not an allowed CPU"
            return report
        safety_cpu = candidate
    try:
        os.sched_setaffinity(0, {safety_cpu})
    except Exception as exc:  # noqa: BLE001
        report["reason"] = f"{type(exc).__name__}: {exc}"
        return report
    report.update({"enabled": True, "safety_cpu": safety_cpu})
    return report


def main(args: list[str] | None = None) -> None:
    stop_event = threading.Event()

    def _request_stop(_signum: int, _frame: Any) -> None:
        stop_event.set()

    affinity_report = _configure_safety_core_affinity()
    rclpy.init(args=args)
    signal.signal(signal.SIGINT, _request_stop)
    signal.signal(signal.SIGTERM, _request_stop)
    node: SafetyMonitorNode | None = None
    executor: Any = None
    spin_thread: threading.Thread | None = None
    try:
        node = SafetyMonitorNode()
        if affinity_report.get("enabled"):
            node.get_logger().info(
                "safety-core placement: safety_monitor_node on CPU "
                f"{affinity_report['safety_cpu']} (shared with sim_node physics/state)"
            )
        from rclpy.executors import SingleThreadedExecutor

        executor = SingleThreadedExecutor()
        executor.add_node(node)

        def _spin_executor() -> None:
            try:
                executor.spin()
            except Exception:  # noqa: BLE001
                pass

        spin_thread = threading.Thread(
            target=_spin_executor, name="safety_monitor_ros_spin", daemon=True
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
                executor.shutdown(timeout_sec=1.0)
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
