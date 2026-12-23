"""ROS 2 executive node exposing /executive/execute_instruction and /bt/snapshot."""

from __future__ import annotations

import json
import os
import signal
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from .configuration import ExecutiveConfigError, load_executive_config
from .executor import InstructionExecution, InstructionInput


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str)


class ExecutiveNode:
    def __init__(self, parameter_overrides: dict[str, Any] | None = None) -> None:
        from rclpy.action import ActionServer
        from rclpy.callback_groups import ReentrantCallbackGroup
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from rclpy.parameter import Parameter

        from embodied_interfaces.action import ExecuteInstruction
        from embodied_interfaces.msg import TaskStatus
        from embodied_interfaces.srv import GetBehaviorTreeSnapshot

        from .ros_adapters import (
            RosPlannerAdapter,
            RosSafetyAdapter,
            RosSceneAdapter,
            RosSkillAdapter,
        )

        overrides = [
            Parameter(name, value=value)
            for name, value in sorted((parameter_overrides or {}).items())
        ]
        self.node = Node("executive_node", parameter_overrides=overrides)
        for name, default in (
            ("config_dir", ""),
            ("executive_config", ""),
            ("action_name", ""),
            ("status_topic", ""),
            ("bt_snapshot_service", ""),
            ("task_planner_action", ""),
            ("scene_update_action", ""),
            ("scene_graph_topic", ""),
            ("scene_get_graph_service", ""),
            ("skill_action", ""),
            ("skill_state_service", ""),
            ("safety_status_topic", ""),
            ("safety_monitor_status_topic", ""),
            ("diagnostics_topic", ""),
            ("tick_period_s", -1.0),
            ("status_publish_period_s", -1.0),
            ("trace_enabled", True),
            ("held_grasp_visual_verification", ""),
        ):
            self.node.declare_parameter(name, default)
        config_dir_raw = str(self.node.get_parameter("config_dir").value or "")
        config_file_raw = str(self.node.get_parameter("executive_config").value or "")
        self.config_dir = Path(config_dir_raw) if config_dir_raw else None
        config = load_executive_config(
            self.config_dir,
            config_file=Path(config_file_raw) if config_file_raw else None,
        )
        interface_updates: dict[str, str] = {}
        for param, field in (
            ("action_name", "execute_instruction_action"),
            ("status_topic", "status_topic"),
            ("bt_snapshot_service", "bt_snapshot_service"),
            ("task_planner_action", "task_planner_action"),
            ("scene_update_action", "scene_update_action"),
            ("scene_graph_topic", "scene_graph_topic"),
            ("scene_get_graph_service", "scene_get_graph_service"),
            ("skill_action", "skill_action"),
            ("skill_state_service", "skill_state_service"),
            ("safety_status_topic", "safety_status_topic"),
            ("safety_monitor_status_topic", "safety_monitor_status_topic"),
            ("diagnostics_topic", "diagnostics_topic"),
        ):
            value = str(self.node.get_parameter(param).value or "")
            if value:
                interface_updates[field] = value
        tick_override = float(self.node.get_parameter("tick_period_s").value)
        status_period_override = float(self.node.get_parameter("status_publish_period_s").value)
        node_updates: dict[str, Any] = {}
        if tick_override > 0.0:
            node_updates["tick_period_s"] = tick_override
        if status_period_override > 0.0:
            node_updates["status_publish_period_s"] = status_period_override
        trace_enabled = bool(self.node.get_parameter("trace_enabled").value)
        held_grasp_param = (
            str(self.node.get_parameter("held_grasp_visual_verification").value or "")
            .strip()
            .lower()
        )
        options_updates: dict[str, Any] = {}
        if held_grasp_param and held_grasp_param != "config":
            if held_grasp_param not in ("true", "false"):
                raise ExecutiveConfigError(
                    "held_grasp_visual_verification parameter must be 'true', 'false' or 'config'"
                )
            options_updates["held_grasp_visual_verification"] = held_grasp_param == "true"
        config = replace(
            config,
            interfaces=replace(config.interfaces, **interface_updates),
            options=(
                replace(config.options, **options_updates) if options_updates else config.options
            ),
            node=replace(config.node, **node_updates) if node_updates else config.node,
            tracing=(config.tracing if trace_enabled else replace(config.tracing, enabled=False)),
        )
        self.config = config
        self.log = self.node.get_logger()
        self.group = ReentrantCallbackGroup()
        self._active_lock = threading.Lock()
        self._active_execution: InstructionExecution | None = None
        self._last_snapshot: dict[str, Any] = {}
        self._last_cancel_callback_monotonic: float | None = None
        self._shutdown = False

        # Dedicated lightweight I/O node/executor for adapters and subscriptions.
        self.io_node = Node(f"executive_io_{os.getpid()}_{id(self)}")
        self.io_executor = SingleThreadedExecutor()
        self.io_executor.add_node(self.io_node)
        self._io_stop = threading.Event()
        self.planner = RosPlannerAdapter(self.io_node, config.interfaces.task_planner_action)
        self.scene = RosSceneAdapter(
            self.io_node,
            update_action=config.interfaces.scene_update_action,
            graph_topic=config.interfaces.scene_graph_topic,
            get_graph_service=config.interfaces.scene_get_graph_service,
        )
        self.skill = RosSkillAdapter(
            self.io_node,
            skill_action=config.interfaces.skill_action,
            state_service=config.interfaces.skill_state_service,
        )
        self.safety = RosSafetyAdapter(
            self.io_node,
            safety_topic=config.interfaces.safety_status_topic,
            monitor_topic=config.interfaces.safety_monitor_status_topic,
            diagnostics_topic=config.interfaces.diagnostics_topic,
            max_age_s=float(config.options.max_safety_status_age_s),
        )
        self._io_thread = threading.Thread(
            target=self._spin_io, name="executive_io_spin", daemon=True
        )
        self._io_thread.start()
        self._TaskStatus = TaskStatus
        self._ExecuteInstruction = ExecuteInstruction
        self._GetBehaviorTreeSnapshot = GetBehaviorTreeSnapshot
        self.status_pub = self.node.create_publisher(TaskStatus, config.interfaces.status_topic, 10)
        self._action_server = ActionServer(
            self.node,
            ExecuteInstruction,
            config.interfaces.execute_instruction_action,
            execute_callback=self._execute_instruction,
            cancel_callback=self._cancel_callback,
            callback_group=self.group,
        )
        self._snapshot_service = self.node.create_service(
            GetBehaviorTreeSnapshot,
            config.interfaces.bt_snapshot_service,
            self._handle_snapshot,
            callback_group=self.group,
        )
        self.log.info(
            f"executive_node ready: action={config.interfaces.execute_instruction_action} "
            f"planner={config.interfaces.task_planner_action} "
            f"scene={config.interfaces.scene_update_action} "
            f"skill={config.interfaces.skill_action} "
            f"snapshot={config.interfaces.bt_snapshot_service} "
            f"config_hash={config.config_hash[:12]}"
        )

    def _spin_io(self) -> None:
        try:
            while not self._io_stop.is_set():
                self.io_executor.spin_once(timeout_sec=0.02)
        except Exception:  # noqa: BLE001
            pass

    def _cancel_callback(self, goal_handle: Any) -> Any:
        from rclpy.action import CancelResponse

        self._last_cancel_callback_monotonic = time.monotonic()
        execution = self._active_execution
        if execution is not None:
            execution.request_cancel("ROS action cancellation requested")
        return CancelResponse.ACCEPT

    def _handle_snapshot(self, request: Any, response: Any) -> Any:
        active = self._active_execution
        payload: dict[str, Any]
        if active is not None:
            payload = active.snapshot_service_payload(str(getattr(request, "task_id", "") or ""))
        else:
            requested = str(getattr(request, "task_id", "") or "")
            snapshot = dict(self._last_snapshot)
            if snapshot and requested and requested != snapshot.get("task_id"):
                payload = {
                    "available": False,
                    "task_id": requested,
                    "message": "no snapshot for requested task id",
                }
            elif snapshot:
                payload = snapshot
            else:
                payload = {
                    "available": False,
                    "task_id": requested,
                    "message": "no behavior-tree snapshot available yet",
                }
        response.available = bool(payload.get("available", False))
        response.task_id = str(payload.get("task_id", "") or "")
        response.tree_status = str(payload.get("tree_status", "") or "")
        response.snapshot_text = str(payload.get("snapshot_text", "") or "")
        response.snapshot_json = str(payload.get("snapshot_json", "{}") or "{}")
        response.context_json = str(payload.get("context_json", "{}") or "{}")
        response.trace_id = str(payload.get("trace_id", "") or "")
        response.message = str(payload.get("message", "") or "")
        return response

    def _publish_status(
        self,
        *,
        state: str,
        task_id: str = "",
        current_skill: str = "",
        progress: float = 0.0,
        message: str = "",
    ) -> None:
        try:
            status = self._TaskStatus()
            status.stamp = self.node.get_clock().now().to_msg()
            status.task_id = str(task_id)
            status.state = str(state)
            status.current_skill = str(current_skill)
            status.progress = float(max(0.0, min(1.0, progress)))
            status.message = str(message)[:400]
            self.status_pub.publish(status)
        except Exception:  # noqa: BLE001
            pass

    def _feedback_message(self, feedback: Any) -> Any:
        message = self._ExecuteInstruction.Feedback()
        message.state = str(feedback.state)
        message.stage = str(feedback.stage)
        message.bt_status = str(feedback.bt_status)
        message.current_skill = str(feedback.current_skill)
        message.step_index = int(feedback.step_index)
        message.recovery_action = str(feedback.recovery_action)
        message.progress = float(feedback.progress)
        message.failure_reason = str(feedback.failure_reason)
        message.message = str(feedback.message)[:400]
        return message

    def _fill_result(self, result_model: Any) -> Any:
        result = self._ExecuteInstruction.Result()
        result.success = bool(result_model.success)
        result.task_id = str(result_model.task_id)
        result.instruction_id = str(result_model.instruction_id)
        result.status = str(result_model.status.value)
        result.error_code = str(result_model.error_code)
        result.message = str(result_model.message)[:1000]
        result.clarification_question = str(result_model.clarification.question)
        result.clarification_json = _json(result_model.clarification.model_dump(mode="json"))
        result.plan_json = _json(result_model.plan)
        result.steps_json = _json(
            [record.model_dump(mode="json") for record in result_model.step_records]
        )
        result.goal_verification_json = _json(
            result_model.goal_verification.model_dump(mode="json")
        )
        result.safety_outcome_json = _json(result_model.safety_outcome)
        result.timing_json = _json(result_model.timing)
        result.recovery_summary_json = _json(
            {
                "recovery_attempts": int(result_model.recovery_attempts),
                "successful_recoveries": int(result_model.successful_recoveries),
                "alternative_grasp_uses": int(result_model.alternative_grasp_uses),
                "motion_replan_count": int(result_model.motion_replan_count),
                "symbolic_replan_count": int(result_model.symbolic_replan_count),
                "records": [
                    record.model_dump(mode="json") for record in result_model.recovery_records
                ],
            }
        )
        result.completed_steps = int(result_model.completed_steps)
        result.failed_steps = int(result_model.failed_steps)
        result.recovery_attempts = int(result_model.recovery_attempts)
        result.trace_id = str(result_model.trace_id)
        result.trace_path = str(result_model.trace_path)
        return result

    def _busy_result(self, request: Any) -> Any:
        result = self._ExecuteInstruction.Result()
        result.success = False
        result.status = "FAILED"
        result.error_code = "BUSY"
        result.message = (
            "another instruction is already active; conflicting concurrent request rejected"
        )
        result.instruction_id = str(getattr(request, "instruction_id", "") or "")
        result.timing_json = _json({"rejected": "busy"})
        return result

    def _execute_instruction(self, goal_handle: Any) -> Any:
        request = goal_handle.request
        if not self._active_lock.acquire(blocking=False):
            result = self._busy_result(request)
            try:
                goal_handle.abort()
            except Exception:  # noqa: BLE001
                pass
            return result
        execution: InstructionExecution | None = None
        try:
            execution = InstructionExecution(
                config=self.config,
                planner=self.planner,
                scene=self.scene,
                skill=self.skill,
                safety=self.safety,
                request=InstructionInput(
                    instruction=str(request.instruction or ""),
                    instruction_id=str(request.instruction_id or ""),
                    allow_clarification_request=bool(request.allow_clarification_request),
                    resource_profile=str(request.resource_profile or ""),
                    execution_options_json=str(request.execution_options_json or ""),
                    timeout_s=float(request.timeout_s or 0.0),
                ),
            )
            self._active_execution = execution
            self._publish_status(
                state="RUNNING",
                task_id=execution.task_id,
                progress=0.0,
                message="instruction accepted",
            )
            tick_period = float(self.config.node.tick_period_s)
            status_period = float(self.config.node.status_publish_period_s)
            last_feedback_version = -1
            last_feedback_wall = 0.0
            last_status_wall = 0.0
            finished = False
            while not self._shutdown:
                if goal_handle.is_cancel_requested and not execution.cancel_requested():
                    execution.request_cancel("ROS action cancellation requested")
                try:
                    finished = execution.tick()
                except Exception as exc:  # noqa: BLE001
                    self.log.error(f"executive tick error: {type(exc).__name__}: {exc}")
                    execution.request_cancel(f"internal tick error: {exc}")
                    finished = execution.tick()
                now = time.monotonic()
                feedback = execution.feedback
                if (
                    execution.feedback_version != last_feedback_version
                    or now - last_feedback_wall >= 0.25
                ):
                    last_feedback_version = execution.feedback_version
                    last_feedback_wall = now
                    try:
                        goal_handle.publish_feedback(self._feedback_message(feedback))
                    except Exception:  # noqa: BLE001
                        pass
                if now - last_status_wall >= status_period:
                    last_status_wall = now
                    state = "RECOVERING" if feedback.recovery_action else "RUNNING"
                    self._publish_status(
                        state=state,
                        task_id=execution.task_id,
                        current_skill=feedback.current_skill,
                        progress=feedback.progress,
                        message=feedback.message or feedback.stage,
                    )
                if finished:
                    break
                time.sleep(max(0.002, min(tick_period, 0.1)))
            if execution.result is None:
                # Shutdown during execution: always produce a structured outcome.
                execution.request_cancel("executive node shutting down")
                execution.tick()
            result_model = execution.result
            if result_model is None:
                result = self._ExecuteInstruction.Result()
                result.success = False
                result.status = "CANCELLED"
                result.error_code = "CANCELLED"
                result.message = "execution stopped before producing a result"
                result.trace_id = execution.trace_id
                result.trace_path = execution.trace.path_string
                try:
                    goal_handle.canceled()
                except Exception:  # noqa: BLE001
                    pass
                return result
            self._last_snapshot = execution.snapshot_service_payload()
            result = self._fill_result(result_model)
            status_name = str(result_model.status.value)
            if status_name == "SUCCESS":
                self._publish_status(
                    state="SUCCEEDED",
                    task_id=result_model.task_id,
                    progress=1.0,
                    message=result_model.message,
                )
                try:
                    goal_handle.succeed()
                except Exception:  # noqa: BLE001
                    pass
            elif status_name == "CANCELLED":
                self._publish_status(
                    state="CANCELED",
                    task_id=result_model.task_id,
                    progress=1.0,
                    message=result_model.message,
                )
                try:
                    goal_handle.canceled()
                except Exception:  # noqa: BLE001
                    pass
            else:
                self._publish_status(
                    state="FAILED",
                    task_id=result_model.task_id,
                    progress=1.0,
                    message=result_model.message,
                )
                try:
                    goal_handle.abort()
                except Exception:  # noqa: BLE001
                    pass
            return result
        except ExecutiveConfigError as exc:
            result = self._ExecuteInstruction.Result()
            result.success = False
            result.status = "FAILED"
            result.error_code = "EXECUTIVE_CONFIG_ERROR"
            result.message = str(exc)
            try:
                goal_handle.abort()
            except Exception:  # noqa: BLE001
                pass
            return result
        except Exception as exc:  # noqa: BLE001
            self.log.error(f"executive instruction failure: {type(exc).__name__}: {exc}")
            result = self._ExecuteInstruction.Result()
            result.success = False
            result.status = "FAILED"
            result.error_code = "INTERNAL_ERROR"
            result.message = f"executive internal error: {type(exc).__name__}: {exc}"
            if execution is not None:
                result.task_id = execution.task_id
                result.instruction_id = execution.instruction_id
                result.trace_id = execution.trace_id
                result.trace_path = execution.trace.path_string
            try:
                goal_handle.abort()
            except Exception:  # noqa: BLE001
                pass
            return result
        finally:
            self._active_execution = None
            try:
                self._active_lock.release()
            except RuntimeError:
                pass

    def shutdown(self) -> None:
        self._shutdown = True
        execution = self._active_execution
        if execution is not None:
            execution.request_cancel("executive node shutdown")
        try:
            self._action_server.destroy()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.node.destroy_service(self._snapshot_service)
        except Exception:  # noqa: BLE001
            pass
        self._io_stop.set()
        try:
            self.io_executor.shutdown(timeout_sec=1.0)
        except Exception:  # noqa: BLE001
            pass
        if self._io_thread.is_alive():
            try:
                self._io_thread.join(timeout=1.5)
            except Exception:  # noqa: BLE001
                pass
        try:
            self.node.destroy_node()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.io_node.destroy_node()
        except Exception:  # noqa: BLE001
            pass
        self.log.info("executive_node shutting down")


def main(args: list[str] | None = None) -> None:
    import rclpy
    from rclpy.executors import MultiThreadedExecutor

    stop_event = threading.Event()

    def _request_stop(_signum: Any, _frame: Any) -> None:
        stop_event.set()

    rclpy.init(args=args)
    signal.signal(signal.SIGINT, _request_stop)
    signal.signal(signal.SIGTERM, _request_stop)
    node: ExecutiveNode | None = None
    executor: MultiThreadedExecutor | None = None
    spin_thread: threading.Thread | None = None
    try:
        node = ExecutiveNode()
        executor = MultiThreadedExecutor(num_threads=8)
        executor.add_node(node.node)

        def _spin() -> None:
            try:
                executor.spin()
            except Exception:  # noqa: BLE001
                pass

        spin_thread = threading.Thread(target=_spin, name="executive_ros_spin", daemon=True)
        spin_thread.start()
        while rclpy.ok() and not stop_event.wait(0.1):
            pass
    except KeyboardInterrupt:
        pass
    finally:
        try:
            signal.signal(signal.SIGINT, signal.SIG_IGN)
        except Exception:  # noqa: BLE001
            pass
        if node is not None:
            try:
                node.shutdown()
            except Exception:  # noqa: BLE001
                pass
        if executor is not None:
            try:
                executor.shutdown(timeout_sec=2.0)
            except Exception:  # noqa: BLE001
                pass
        if spin_thread is not None and spin_thread.is_alive():
            try:
                spin_thread.join(timeout=2.0)
            except Exception:  # noqa: BLE001
                pass
        try:
            rclpy.shutdown()
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    main()
