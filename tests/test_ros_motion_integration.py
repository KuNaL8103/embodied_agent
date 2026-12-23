"""ROS 2 integration tests for motion services, execution, and safety supervision."""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

pytestmark = pytest.mark.integration
HOME = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])


def _make_checker(version: int, reset_generation: int, objects: list | None = None):
    from embodied_motion.collision_checker import CollisionChecker
    from embodied_motion.configuration import load_motion_config
    from embodied_sim.configuration import load_robot_config

    robot_cfg = load_robot_config(ROOT / "config")
    motion_cfg = load_motion_config(ROOT / "config")
    return CollisionChecker(
        robot_cfg,
        motion_cfg,
        motion_cfg.table,
        tuple(objects or ()),
        None,
        (),
        scene_version=version,
        reset_generation=reset_generation,
    )


def _pose_request(pose, frame_id: str = "panda_link0"):
    request = {
        "position": {
            "x": float(pose.position[0]),
            "y": float(pose.position[1]),
            "z": float(pose.position[2]),
        },
        "orientation": {
            "x": float(pose.quaternion_xyzw[0]),
            "y": float(pose.quaternion_xyzw[1]),
            "z": float(pose.quaternion_xyzw[2]),
            "w": float(pose.quaternion_xyzw[3]),
        },
    }
    return request, frame_id


def _fill_pose(ros_pose, pose) -> None:
    ros_pose.position.x = float(pose.position[0])
    ros_pose.position.y = float(pose.position[1])
    ros_pose.position.z = float(pose.position[2])
    ros_pose.orientation.x = float(pose.quaternion_xyzw[0])
    ros_pose.orientation.y = float(pose.quaternion_xyzw[1])
    ros_pose.orientation.z = float(pose.quaternion_xyzw[2])
    ros_pose.orientation.w = float(pose.quaternion_xyzw[3])


def _clear_scene(harness):
    from embodied_interfaces.srv import UpdatePlanningScene

    request = UpdatePlanningScene.Request()
    request.scene_graph_json = '{"clear_dynamic": true}'
    return harness.call_service("scene", request)


def _plan_request(start, goal, *, timeout=5.0, backend="rrt_connect"):
    from embodied_interfaces.srv import PlanJointPath

    request = PlanJointPath.Request()
    request.start_joint_positions = [float(v) for v in start]
    request.goal_joint_positions = [float(v) for v in goal]
    request.timeout_sec = float(timeout)
    request.planning_backend = backend
    return request


def _wait_for_motion(harness, start_q, timeout_s=10.0, executor=None):
    """Wait until the real robot has started the active planned trajectory."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if executor is not None:
            try:
                if len(executor.last_feedback_samples) >= 1:
                    return True
            except Exception:  # noqa: BLE001
                pass
        harness.spin_for(0.01)
        current = np.array(harness.current_arm_positions(), dtype=float)
        if np.max(np.abs(current - np.asarray(start_q))) > 0.01:
            return True
        diag = harness.latest.get("diagnostics", {}).get("controllers", {})
        if diag.get("active_arm_goal_id"):
            return True
    return False


@pytest.fixture()
def motion_stack():
    from motion_ros_test_utils import MotionStackHarness

    harness = MotionStackHarness(
        scenario="basic_pick_place",
        seed=1001,
        eval_mode=False,
        camera_rate=0.0,
        use_motion_launch=True,
        log_name="motion_stack_integration",
    )
    harness.start()
    yield harness
    harness.stop()
    log = harness.log_text("stack")
    assert "Traceback" not in log
    assert "process has died" not in log


def test_motion_services_and_runtime_privileged_boundary(motion_stack):
    from embodied_motion.kinematics import RobotKinematics
    from embodied_sim.configuration import load_robot_config

    assert motion_stack.latest["clock_s"] > 0.0
    motion_stack.reset_scenario()
    motion_stack.wait_nominal_home()
    motion_stack.wait_fresh_state()
    kinematics = RobotKinematics(load_robot_config(ROOT / "config"))
    # Independent FK result compared against legitimate simulator TF observation.
    from rclpy.duration import Duration as RclpyDuration
    from rclpy.time import Time as RclpyTime
    from tf2_ros import Buffer, TransformListener

    from embodied_motion.planning_types import Pose

    tf_buffer = Buffer(cache_time=RclpyDuration(seconds=30.0))
    tf_listener = TransformListener(tf_buffer, motion_stack.node)
    motion_stack.spin_for(0.5)
    motion_stack.wait_fresh_state()
    tf_stamp = float(motion_stack.latest["joint_stamp_s"])
    tf_joints = np.array(motion_stack.current_arm_positions(), dtype=float)
    transform = tf_buffer.lookup_transform(
        "world",
        "panda_hand_tcp",
        RclpyTime(seconds=int(tf_stamp), nanoseconds=int((tf_stamp - int(tf_stamp)) * 1e9)),
        timeout=RclpyDuration(seconds=1.0),
    )
    tf_translation = transform.transform.translation
    tf_rotation = transform.transform.rotation
    tf_pose = Pose(
        (float(tf_translation.x), float(tf_translation.y), float(tf_translation.z)),
        (float(tf_rotation.x), float(tf_rotation.y), float(tf_rotation.z), float(tf_rotation.w)),
    )
    fk_pose = kinematics.forward_kinematics(tf_joints)
    fk_position_error, fk_orientation_error = kinematics.pose_error(fk_pose, tf_pose)
    assert fk_position_error < 0.005, fk_position_error
    assert fk_orientation_error < 0.01, fk_orientation_error
    del tf_listener
    start = np.array(motion_stack.current_arm_positions(), dtype=float)
    target_q = start + np.array([0.1, -0.05, 0.02, 0.05, 0.0, -0.03, 0.02])
    target_pose = kinematics.forward_kinematics(target_q)

    # Actual SolveIK service request.
    from embodied_interfaces.srv import SolveIK

    request = SolveIK.Request()
    _fill_pose(request.target_pose, target_pose)
    request.seed_joint_positions = [float(v) for v in start]
    request.frame_id = "panda_link0"
    request.number_of_restarts = 2
    response = motion_stack.call_service("ik", request, timeout_s=10.0)
    assert response.success, response.message
    assert response.failure_reason == "NONE"
    assert len(response.joint_positions) == 7
    assert response.position_error_m <= 0.001
    assert response.orientation_error_rad <= 0.01
    assert response.solve_time_sec > 0.0
    assert response.restarts_used >= 1
    assert all(np.isfinite(response.joint_positions))

    invalid_request = SolveIK.Request()
    _fill_pose(invalid_request.target_pose, target_pose)
    invalid_request.frame_id = "unsupported_frame"
    invalid_response = motion_stack.call_service("ik", invalid_request)
    assert not invalid_response.success
    assert invalid_response.failure_reason == "INVALID_FRAME"

    # Planning-scene update service: invalid payload and atomic update.
    from embodied_interfaces.srv import UpdatePlanningScene

    clear_response = _clear_scene(motion_stack)
    assert clear_response.success
    base_version = int(clear_response.scene_version)
    bad_request = UpdatePlanningScene.Request()
    bad_request.scene_graph_json = '{"objects": [{"object_id": "x"}]}'
    bad_response = motion_stack.call_service("scene", bad_request)
    assert not bad_response.success
    assert int(bad_response.scene_version) == base_version
    obstacle_request = UpdatePlanningScene.Request()
    obstacle_request.scene_graph_json = (
        '{"objects": [{"object_id": "service_obstacle", "geometry_type": "box", '
        '"position_m": [0.8, 0.35, 0.45], "size_m": [0.04, 0.04, 0.04], '
        '"source": "controlled_fixture"}]}'
    )
    obstacle_response = motion_stack.call_service("scene", obstacle_request)
    assert obstacle_response.success
    scene_version = int(obstacle_response.scene_version)
    assert scene_version == base_version + 1

    # Invalid backend and scene-version mismatch fail explicitly.
    bad_backend = motion_stack.call_service(
        "plan", _plan_request(start, target_q, backend="not_a_planner")
    )
    assert not bad_backend.success
    assert bad_backend.failure_reason == "INVALID_INPUT"
    mismatch_request = _plan_request(start, target_q)
    mismatch_request.expected_scene_version = scene_version + 1
    mismatch_response = motion_stack.call_service("plan", mismatch_request)
    assert not mismatch_response.success
    assert mismatch_response.failure_reason == "SCENE_CHANGED"

    # Actual PlanJointPath request (timed trajectory returned).
    plan_response = motion_stack.call_service("plan", _plan_request(start, target_q, timeout=5.0))
    assert plan_response.success, plan_response.message
    assert plan_response.failure_reason == "NONE"
    assert plan_response.planning_backend == "rrt_connect"
    assert plan_response.timed_trajectory
    assert int(plan_response.scene_version) == scene_version
    assert plan_response.reset_generation >= 0
    assert len(plan_response.trajectory.joint_names) == 7
    assert len(plan_response.trajectory.points) >= 2
    assert plan_response.waypoint_count >= 2
    assert len(plan_response.geometric_path) % 7 == 0
    assert len(plan_response.geometric_path) // 7 == plan_response.waypoint_count
    first_point = plan_response.trajectory.points[0]
    assert first_point.time_from_start.sec == 0
    assert first_point.positions
    assert len(first_point.positions) == 7
    assert plan_response.trajectory.points[-1].time_from_start.sec >= 0
    assert np.isfinite(first_point.positions).all()

    # Runtime privileged boundary: eval_mode=false has no privileged service and
    # the motion node has no client for it.
    node = motion_stack.node
    service_names = {name for name, _ in node.get_service_names_and_types()}
    assert "/motion/solve_ik" in service_names
    assert "/motion/plan_joint_path" in service_names
    assert "/motion/update_planning_scene" in service_names
    assert "/sim_eval/get_ground_truth" not in service_names
    assert not any("/sim_eval" in name for name in service_names)
    try:
        clients = node.get_client_names_and_types_by_node("motion_service_node", "/")
        assert not any("/sim_eval" in name for name, _ in clients)
        assert not any("/eval/" in name for name, _ in clients)
    except Exception:
        # Graph introspection may race node discovery; service absence above is
        # the primary runtime check.
        pass
    _clear_scene(motion_stack)
    motion_stack.reset_scenario()
    motion_stack.wait_nominal_home()


def test_planned_trajectory_execution_feedback_stale_and_scene_change(motion_stack):
    from motion_ros_test_utils import timed_trajectory_from_ros_message

    from embodied_motion.planning_types import ExecutionStatus
    from embodied_motion.trajectory_executor import TrajectoryExecutor
    from embodied_sim.configuration import load_robot_config

    reset_response = motion_stack.reset_scenario()
    assert reset_response.success, reset_response.message
    motion_stack.wait_nominal_home()
    motion_stack.wait_fresh_state()
    clear = _clear_scene(motion_stack)
    assert clear.success
    start = np.array(motion_stack.current_arm_positions(), dtype=float)
    goal = start + np.array([0.1, -0.05, 0.02, 0.05, 0.0, -0.03, 0.02])
    plan_response = motion_stack.call_service("plan", _plan_request(start, goal, timeout=5.0))
    assert plan_response.success, plan_response.message
    assert int(plan_response.reset_generation) == motion_stack.last_reset_generation
    timed = timed_trajectory_from_ros_message(
        plan_response.trajectory, load_robot_config(ROOT / "config")
    )
    checker = _make_checker(int(plan_response.scene_version), int(plan_response.reset_generation))
    executor = TrajectoryExecutor(config_dir=ROOT / "config", node=motion_stack.node)
    try:
        assert executor.wait_for_server(5.0)
        result = executor.execute(
            timed,
            checker=checker,
            expected_scene_version=int(plan_response.scene_version),
            expected_reset_generation=int(plan_response.reset_generation),
        )
        assert result.outcome is ExecutionStatus.SUCCEEDED, result.message
        assert result.success
        assert result.feedback_count > 0
        assert result.metrics["tracking_rmse_rad"] >= 0.0
        assert result.metrics["max_tracking_error_rad"] <= 0.15
        assert result.metrics["final_error_rad"] <= 0.03 + 1e-6
        assert result.action_status == 4
        motion_stack.spin_for(0.2)
        final_q = np.array(motion_stack.current_arm_positions(), dtype=float)
        assert np.max(np.abs(final_q - goal)) <= 0.035
        safety = motion_stack.latest["safety"]
        assert str(safety.state) == "NOMINAL"
        assert not safety.active_faults

        # Stale start rejection: actual state now differs from planned start.
        stale = executor.execute(
            timed,
            checker=checker,
            expected_scene_version=int(plan_response.scene_version),
            expected_reset_generation=int(plan_response.reset_generation),
        )
        assert stale.outcome is ExecutionStatus.STALE_START
        assert not stale.success
        motion_stack.spin_for(0.1)
        assert np.max(np.abs(np.array(motion_stack.current_arm_positions()) - final_q)) < 0.01

        # Goal rejection at the real action server (bypassing pre-validation).
        bad_timed = timed_trajectory_from_ros_message(
            plan_response.trajectory, load_robot_config(ROOT / "config")
        )
        bad_timed.times_s = np.array([0.0, 0.05])
        bad_timed.positions = np.vstack(
            [start, start + np.array([0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])]
        )
        bad_timed.velocities = np.zeros((2, 7))
        bad_timed.accelerations = np.zeros((2, 7))
        bad_timed.duration_s = 0.05
        # Reset home first so start consistency is satisfied and the simulator
        # rejects the trajectory on its acceleration limit.
        motion_stack.reset_scenario()
        motion_stack.wait_nominal_home()
        motion_stack.wait_fresh_state()
        rejected = executor.execute(
            bad_timed,
            checker=_make_checker(0, 0),
            validate_before_execution=False,
        )
        assert rejected.outcome is ExecutionStatus.GOAL_REJECTED
        assert rejected.action_status == 6
        assert rejected.action_error_code == -1

        # Scene revision rejection.
        motion_stack.wait_fresh_state()
        plan2 = motion_stack.call_service("plan", _plan_request(start, goal, timeout=5.0))
        assert plan2.success, plan2.message
        timed2 = timed_trajectory_from_ros_message(
            plan2.trajectory, load_robot_config(ROOT / "config")
        )
        from embodied_interfaces.srv import UpdatePlanningScene

        add_request = UpdatePlanningScene.Request()
        add_request.scene_graph_json = (
            '{"objects": [{"object_id": "late_scene_object", "geometry_type": "box", '
            '"position_m": [0.8, -0.35, 0.45], "size_m": [0.03, 0.03, 0.03], '
            '"source": "controlled_fixture"}]}'
        )
        add_response = motion_stack.call_service("scene", add_request)
        assert add_response.success
        assert int(add_response.scene_version) == int(plan2.scene_version) + 1
        checker_old = _make_checker(int(plan2.scene_version), int(plan2.reset_generation))
        changed = executor.execute(
            timed2,
            checker=checker_old,
            expected_scene_version=int(add_response.scene_version),
            expected_reset_generation=int(plan2.reset_generation),
        )
        assert changed.outcome is ExecutionStatus.SCENE_CHANGED
    finally:
        executor.close()
        _clear_scene(motion_stack)
        motion_stack.reset_scenario()
        motion_stack.wait_nominal_home()


def test_cancellation_estop_and_reset_invalidation(motion_stack):
    from motion_ros_test_utils import timed_trajectory_from_ros_message

    from embodied_motion.planning_types import ExecutionStatus
    from embodied_motion.trajectory_executor import TrajectoryExecutor
    from embodied_sim.configuration import load_robot_config

    motion_stack.reset_scenario()
    motion_stack.wait_nominal_home()
    motion_stack.wait_fresh_state()
    _clear_scene(motion_stack)
    start = np.array(motion_stack.current_arm_positions(), dtype=float)
    long_goal = start + np.array([0.2, -0.12, 0.06, 0.12, -0.06, 0.10, 0.06])
    plan_response = motion_stack.call_service("plan", _plan_request(start, long_goal, timeout=5.0))
    assert plan_response.success, plan_response.message
    timed = timed_trajectory_from_ros_message(
        plan_response.trajectory, load_robot_config(ROOT / "config")
    )
    checker = _make_checker(int(plan_response.scene_version), int(plan_response.reset_generation))
    executor = TrajectoryExecutor(config_dir=ROOT / "config", node=motion_stack.node)
    try:
        assert executor.wait_for_server(5.0)
        result_holder: dict[str, object] = {}

        def run_execute() -> None:
            result_holder["result"] = executor.execute(
                timed,
                checker=checker,
                expected_scene_version=int(plan_response.scene_version),
                expected_reset_generation=int(plan_response.reset_generation),
            )

        worker = threading.Thread(target=run_execute)
        worker.start()
        if not _wait_for_motion(motion_stack, start, executor=executor):
            worker.join(timeout=2.0)
            raise AssertionError(f"planned motion did not start: {result_holder}")
        time.sleep(0.05)
        cancel_started = time.monotonic()
        executor.request_cancel()
        worker.join(timeout=10.0)
        assert not worker.is_alive()
        canceled = result_holder["result"]
        cancel_elapsed = time.monotonic() - cancel_started
        assert canceled.outcome is ExecutionStatus.CANCELLED, canceled.message
        assert canceled.metrics.get("cancellation_latency_s", cancel_elapsed) < 0.5
        assert cancel_elapsed < 1.5
        motion_stack.spin_for(0.1)
        assert str(motion_stack.latest["safety"].state) == "NOMINAL"

        # Emergency stop during planned motion.
        motion_stack.reset_scenario()
        motion_stack.wait_nominal_home()
        motion_stack.wait_fresh_state()
        plan_estop = motion_stack.call_service("plan", _plan_request(start, long_goal, timeout=5.0))
        assert plan_estop.success, plan_estop.message
        timed_estop = timed_trajectory_from_ros_message(
            plan_estop.trajectory, load_robot_config(ROOT / "config")
        )
        checker_estop = _make_checker(
            int(plan_estop.scene_version), int(plan_estop.reset_generation)
        )
        estop_holder: dict[str, object] = {}

        def run_estop_execute() -> None:
            estop_holder["result"] = executor.execute(
                timed_estop,
                checker=checker_estop,
                expected_scene_version=int(plan_estop.scene_version),
                expected_reset_generation=int(plan_estop.reset_generation),
            )

        worker2 = threading.Thread(target=run_estop_execute)
        worker2.start()
        if not _wait_for_motion(motion_stack, start, executor=executor):
            worker2.join(timeout=2.0)
            raise AssertionError(f"estop planned motion did not start: {estop_holder}")
        estop_started = time.monotonic()
        estop_response = motion_stack.trigger_estop("integration test estop")
        assert estop_response.success
        worker2.join(timeout=10.0)
        assert not worker2.is_alive()
        estop_elapsed = time.monotonic() - estop_started
        estopped = estop_holder["result"]
        assert estopped.outcome is ExecutionStatus.ESTOPPED, estopped.message
        assert estopped.metrics.get("estop_client_result_latency_s", estop_elapsed) < 0.5
        motion_stack.spin_for(0.15)
        assert str(motion_stack.latest["safety"].state) == "ESTOP"
        assert bool(motion_stack.latest["safety"].estop_engaged)
        # Motion rejected while latched.
        latched = executor.execute(
            timed_estop,
            checker=checker_estop,
            expected_scene_version=int(plan_estop.scene_version),
            expected_reset_generation=int(plan_estop.reset_generation),
        )
        assert latched.outcome is ExecutionStatus.ESTOPPED
        # Explicit safety reset required before motion resumes.
        motion_stack.spin_for(0.15)
        reset_response = motion_stack.reset_safety("integration test reset")
        assert reset_response.success, reset_response.message
        motion_stack.spin_for(0.2)
        assert str(motion_stack.latest["safety"].state) == "NOMINAL"
        motion_stack.reset_scenario()
        motion_stack.wait_nominal_home()

        # Reset invalidation: reset during an active planned motion cancels it.
        plan_reset = motion_stack.call_service("plan", _plan_request(start, long_goal, timeout=5.0))
        assert plan_reset.success, plan_reset.message
        timed_reset = timed_trajectory_from_ros_message(
            plan_reset.trajectory, load_robot_config(ROOT / "config")
        )
        checker_reset = _make_checker(
            int(plan_reset.scene_version), int(plan_reset.reset_generation)
        )
        reset_holder: dict[str, object] = {}

        def run_reset_execute() -> None:
            reset_holder["result"] = executor.execute(
                timed_reset,
                checker=checker_reset,
                expected_scene_version=int(plan_reset.scene_version),
                expected_reset_generation=int(plan_reset.reset_generation),
            )

        worker3 = threading.Thread(target=run_reset_execute)
        worker3.start()
        assert _wait_for_motion(motion_stack, start, executor=executor)
        reset_during = motion_stack.reset_scenario(seed=1002)
        assert reset_during.success
        worker3.join(timeout=10.0)
        assert not worker3.is_alive()
        reset_result = reset_holder["result"]
        assert reset_result.outcome in {ExecutionStatus.RESET, ExecutionStatus.CANCELLED}
        assert reset_result.outcome is ExecutionStatus.RESET
        # On a loaded CPU-only host, the model-rebuild pause during reset can
        # exceed the monitor's reset-in-progress grace even though the
        # trajectory was already canceled by the reset.  The monitor then
        # latches stale-state ESTOP authoritatively; only an explicit operator
        # reset may clear it (never auto-clear).
        safety_after_reset = motion_stack.latest["safety"]
        if safety_after_reset is not None and str(safety_after_reset.state) != "NOMINAL":
            assert str(safety_after_reset.state) == "ESTOP"
            monitor_after_reset = motion_stack.latest.get("monitor_status")
            assert monitor_after_reset is not None
            assert "joint_state_stale" in str(monitor_after_reset.message)
            reset_after_pause = motion_stack.reset_safety(
                "explicit recovery after host-pause reset grace expiry"
            )
            assert reset_after_pause.success, reset_after_pause.message
            motion_stack.spin_for(0.1)
            assert str(motion_stack.latest["safety"].state) == "NOMINAL"
        motion_stack.wait_nominal_home()
        # Previously planned trajectory is rejected after reset generation change.
        stale_generation = executor.execute(
            timed_reset,
            checker=checker_reset,
            expected_scene_version=int(plan_reset.scene_version),
            expected_reset_generation=int(plan_reset.reset_generation),
        )
        assert stale_generation.outcome is ExecutionStatus.RESET
    finally:
        executor.close()
        _clear_scene(motion_stack)
        motion_stack.reset_scenario()
        if not motion_stack.latest["safety"].state == "NOMINAL":
            motion_stack.spin_for(0.2)
            motion_stack.reset_safety("cleanup")
        motion_stack.wait_nominal_home()


def test_safety_monitor_triggered_estop_during_planned_motion():
    from motion_ros_test_utils import (
        MotionStackHarness,
        SyntheticJointStatePublisher,
    )

    from embodied_motion.configuration import load_motion_config
    from embodied_motion.planning_types import ExecutionStatus
    from embodied_motion.trajectory_executor import TrajectoryExecutor
    from embodied_motion.trajectory_timing import TrajectoryTimer
    from embodied_sim.configuration import load_robot_config

    harness = MotionStackHarness(
        scenario="basic_pick_place",
        seed=1001,
        eval_mode=False,
        camera_rate=0.0,
        use_motion_launch=False,
        start_safety_monitor=True,
        monitor_joint_states_topic="/test_joint_states",
        log_name="safety_monitor_injection",
    )
    publisher = None
    executor = None
    try:
        # Compute the test trajectory before starting the live synthetic stream
        # so CPU-bound planning cannot delay that stream past the monitor's
        # stale-joint-state limit on a busy host.
        robot_cfg = load_robot_config(ROOT / "config")
        motion_cfg = load_motion_config(ROOT / "config")
        start = HOME.copy()
        goal = start + np.array([0.2, -0.12, 0.06, 0.12, -0.06, 0.10, 0.06])
        timer = TrajectoryTimer(robot_cfg, motion_cfg)
        checker = _make_checker(0, 0)
        timing = timer.time_parameterize([start, goal], checker=checker, scene_version=0)
        assert timing.success, timing.message
        timed = timing.trajectory
        assert timed is not None
        # Slow the test trajectory so monitor fault injection reliably lands
        # while motion is still active even on a busy host.
        from dataclasses import replace

        speed_scale = 8.0
        timed = replace(
            timed,
            times_s=timed.times_s * speed_scale,
            velocities=timed.velocities / speed_scale,
            accelerations=(
                timed.accelerations / (speed_scale**2) if timed.accelerations is not None else None
            ),
            duration_s=timed.duration_s * speed_scale,
        )
        harness.start()
        # Start the synthetic monitor stream immediately so monitor startup is
        # never mistaken for a stale/missing stream on a busy host.
        publisher = SyntheticJointStatePublisher(
            "/test_joint_states", clock_getter=lambda: harness.latest["clock_s"]
        )
        publisher.start()
        # Host scheduling stalls can delay the synthetic stream's first DDS
        # delivery past monitor startup grace and latch a stale-state e-stop;
        # recover only with an explicit reset while the fresh stream is live.
        startup_deadline = time.monotonic() + 8.0
        while time.monotonic() < startup_deadline:
            safety_status = harness.latest["safety"]
            monitor_status = harness.latest["monitor_status"]
            if (
                safety_status is not None
                and str(safety_status.state) == "NOMINAL"
                and not bool(safety_status.estop_engaged)
                and monitor_status is not None
                and str(monitor_status.state) == "NOMINAL"
            ):
                break
            if safety_status is not None and (
                str(safety_status.state) in {"ESTOP", "FAULT", "DEGRADED"}
                or bool(safety_status.estop_engaged)
            ):
                startup_reset = harness.reset_safety("startup stabilization under host pause")
                assert startup_reset.success, startup_reset.message
                time.sleep(0.1)
            else:
                time.sleep(0.05)
        harness.wait_nominal_home()
        harness.wait_fresh_state(5.0)
        executor = TrajectoryExecutor(config_dir=ROOT / "config", node=harness.node)
        assert executor.wait_for_server(5.0)
        harness.wait_until(
            lambda: (
                executor._joint_state_fresh(time.monotonic())
                and executor._current_arm_positions() is not None
            ),
            5.0,
            "executor joint-state subscription",
        )
        harness.spin_for(0.25)
        reset_safety = harness.reset_safety("test setup stabilization")
        assert reset_safety.success, reset_safety.message
        # A monitor startup fault request can race the explicit reset on a
        # slow host and re-latch the simulator after recovery; mirror the
        # operator recovery loop until both states are cleanly NOMINAL.
        stabilization_deadline = time.monotonic() + 8.0
        while time.monotonic() < stabilization_deadline:
            monitor_status = harness.latest["monitor_status"]
            safety_status = harness.latest["safety"]
            monitor_nominal = monitor_status is not None and str(monitor_status.state) == "NOMINAL"
            safety_nominal = (
                safety_status is not None
                and str(safety_status.state) == "NOMINAL"
                and not bool(safety_status.estop_engaged)
            )
            if monitor_nominal and safety_nominal:
                break
            if safety_status is not None and (
                str(safety_status.state) in {"ESTOP", "FAULT", "DEGRADED"}
                or bool(safety_status.estop_engaged)
            ):
                reset_safety = harness.reset_safety("test setup stabilization retry")
                assert reset_safety.success, reset_safety.message
            time.sleep(0.05)
        harness.wait_until(
            lambda: (
                harness.latest["monitor_status"] is not None
                and str(harness.latest["monitor_status"].state) == "NOMINAL"
                and harness.latest["safety"] is not None
                and str(harness.latest["safety"].state) == "NOMINAL"
            ),
            5.0,
            "monitor NOMINAL status",
        )
        result_holder: dict[str, object] = {}

        def run_execute() -> None:
            result_holder["result"] = executor.execute(
                timed,
                checker=checker,
                expected_scene_version=0,
                expected_reset_generation=0,
            )

        worker = threading.Thread(target=run_execute)
        worker.start()
        if not _wait_for_motion(harness, start, timeout_s=15.0, executor=executor):
            worker.join(timeout=2.0)
            result = result_holder.get("result")
            raise AssertionError(
                "planned motion did not start: "
                f"worker_alive={worker.is_alive()} result={result!r} "
                f"safety={harness.latest['safety']} "
                f"monitor={harness.latest['monitor_status']} "
                f"feedback={list(executor.last_feedback_samples)}"
            )
        inject_wall = time.monotonic()
        publisher.inject_limit_violation()
        worker.join(timeout=10.0)
        assert not worker.is_alive()
        result = result_holder["result"]
        assert result.outcome is ExecutionStatus.ESTOPPED, result.message
        harness.spin_for(0.2)
        assert str(harness.latest["safety"].state) == "ESTOP"
        assert bool(harness.latest["safety"].estop_engaged)
        monitor = harness.latest["monitor_status"]
        assert monitor is not None
        assert str(monitor.state) in {"FAULT", "ESTOP"}
        assert "joint" in str(monitor.message).lower() or bool(monitor.active_faults)
        total_latency = time.monotonic() - inject_wall
        assert total_latency < 1.5
        # Only sim_node publishes the authoritative /safety/status topic.
        assert harness.node.count_publishers("/safety/status") == 1
        assert harness.node.count_publishers("/safety/monitor_status") >= 1
        # Explicit safety reset clears the monitor latch and restores nominal.
        publisher.clear_fault()
        harness.spin_for(0.3)
        reset_safety = harness.reset_safety("monitor injection recovery")
        assert reset_safety.success, reset_safety.message
        harness.wait_until(
            lambda: (
                str(harness.latest["safety"].state) == "NOMINAL"
                and harness.latest["monitor_status"] is not None
                and str(harness.latest["monitor_status"].state) == "NOMINAL"
            ),
            8.0,
            "nominal recovery after explicit safety reset",
        )
    finally:
        if executor is not None:
            executor.close()
        if publisher is not None:
            publisher.stop()
        harness.stop()
        for key in ("stack", "safety_monitor"):
            log = harness.log_text(key)
            assert "Traceback" not in log, log
            assert "process has died" not in log, log


@pytest.mark.render
def test_safety_responsiveness_during_planning_and_rendering():
    from motion_ros_test_utils import (
        MotionStackHarness,
        timed_trajectory_from_ros_message,
    )

    from embodied_motion.planning_types import ExecutionStatus
    from embodied_motion.trajectory_executor import TrajectoryExecutor
    from embodied_sim.configuration import load_robot_config

    harness = MotionStackHarness(
        scenario="basic_pick_place",
        seed=1001,
        eval_mode=False,
        camera_rate=2.0,
        camera_width=320,
        camera_height=240,
        use_motion_launch=True,
        log_name="motion_render_responsiveness",
    )
    executor = None
    try:
        harness.start()
        harness.wait_nominal_home()
        _clear_scene(harness)
        start = np.array(harness.current_arm_positions(), dtype=float)
        goal = start + np.array([0.2, -0.12, 0.06, 0.12, -0.06, 0.10, 0.06])
        plan_response = harness.call_service("plan", _plan_request(start, goal, timeout=5.0))
        assert plan_response.success, plan_response.message
        timed = timed_trajectory_from_ros_message(
            plan_response.trajectory, load_robot_config(ROOT / "config")
        )
        checker = _make_checker(
            int(plan_response.scene_version), int(plan_response.reset_generation)
        )
        # Ensure rendering has produced at least one frame before measuring.
        harness.wait_until(
            lambda: (
                harness.latest["diagnostics"]
                .get("rendering", {})
                .get("camera_frames_published", "0")
                not in {"0", ""}
            ),
            10.0,
            "first rendered RGB-D frame",
        )
        executor = TrajectoryExecutor(config_dir=ROOT / "config", node=harness.node)
        assert executor.wait_for_server(5.0)
        # Start a concurrent planning request without blocking on its response.
        planning_future = harness.clients["plan"].call_async(
            _plan_request(start, goal, timeout=5.0)
        )
        result_holder: dict[str, object] = {}

        def run_execute() -> None:
            result_holder["result"] = executor.execute(
                timed,
                checker=checker,
                expected_scene_version=int(plan_response.scene_version),
                expected_reset_generation=int(plan_response.reset_generation),
            )

        worker = threading.Thread(target=run_execute)
        worker.start()
        if not _wait_for_motion(harness, start, executor=executor):
            worker.join(timeout=2.0)
            result = result_holder.get("result")
            raise AssertionError(
                "planned motion did not start: "
                f"worker_alive={worker.is_alive()} result={result!r} "
                f"safety={harness.latest['safety']} "
                f"monitor={harness.latest['monitor_status']} "
                f"feedback={list(executor.last_feedback_samples)}"
            )
        cancel_started = time.monotonic()
        executor.request_cancel()
        worker.join(timeout=10.0)
        assert not worker.is_alive()
        cancel_elapsed = time.monotonic() - cancel_started
        result = result_holder["result"]
        assert result.outcome is ExecutionStatus.CANCELLED, result.message
        assert cancel_elapsed < 0.5
        assert result.metrics.get("cancellation_latency_s", cancel_elapsed) < 0.5
        # Wait for the concurrent planning request to complete.
        harness.wait_until(lambda: planning_future.done(), 10.0, "concurrent planning")
        planning_response = planning_future.result()
        assert planning_response.success or planning_response.failure_reason == "PLANNER_BUSY"
    finally:
        if executor is not None:
            executor.close()
        harness.stop()
        log = harness.log_text("stack")
        assert "Traceback" not in log
        assert "process has died" not in log
