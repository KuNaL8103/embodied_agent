"""Unified full-system bringup for the autonomous manipulation stack.

Starts the single-owner simulator, independent safety monitor, motion services,
perception, scene understanding, manipulation skill server, local symbolic task
planner, behavior-tree executive and readiness probe.  Normal operation uses
``eval_mode=false`` so privileged evaluation and fault-injection interfaces are
absent; evaluation tooling must explicitly enable ``eval_mode:=true``.
"""

from __future__ import annotations

import os
import shutil

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def _default_auxiliary_cpus() -> str:
    """Reserve the lowest logical CPU for safety-critical nodes on >=8-CPU hosts.

    Auxiliary nodes are pinned to the remaining CPUs when ``taskset`` is
    available.  ``safety_core_placement`` accepts ``auto`` (lowest allowed
    logical CPU with rendering moved to the other CPUs), ``disabled`` (no
    pinning) or an explicit logical CPU number; when an explicit CPU is chosen,
    pass matching ``auxiliary_cpus`` if automatic default placement would
    overlap.  Smaller hosts keep the safe fallback of no auxiliary CPU pinning.
    """
    if shutil.which("taskset") is None:
        return ""
    try:
        cpus = sorted(int(value) for value in os.sched_getaffinity(0))
    except Exception:  # noqa: BLE001
        return ""
    if len(cpus) < 8:
        return ""
    return ",".join(str(cpu) for cpu in cpus[1:])


def generate_launch_description() -> LaunchDescription:
    scenario = LaunchConfiguration("scenario")
    seed = LaunchConfiguration("seed")
    headless = LaunchConfiguration("headless")
    viewer = LaunchConfiguration("viewer")
    eval_mode = LaunchConfiguration("eval_mode")
    rtf = LaunchConfiguration("rtf")
    camera_rate = LaunchConfiguration("camera_rate")
    camera_width = LaunchConfiguration("camera_width")
    camera_height = LaunchConfiguration("camera_height")
    config_dir = LaunchConfiguration("config_dir")
    model_root = LaunchConfiguration("model_root")
    resource_profile = LaunchConfiguration("resource_profile")
    planner_model = LaunchConfiguration("planner_model")
    planner_expected_digest = LaunchConfiguration("planner_expected_digest")
    planner_timeout_s = LaunchConfiguration("planner_timeout_s")
    planner_keep_alive = LaunchConfiguration("planner_keep_alive")
    planner_num_thread = LaunchConfiguration("planner_num_thread")
    perception_timeout = LaunchConfiguration("perception_timeout")
    scene_timeout = LaunchConfiguration("scene_timeout")
    observation_wait_timeout = LaunchConfiguration("observation_wait_timeout")
    action_result_timeout_margin_s = LaunchConfiguration("action_result_timeout_margin_s")
    enable_trace = LaunchConfiguration("enable_trace")
    executive_tick_period_s = LaunchConfiguration("executive_tick_period_s")
    held_grasp_visual_verification = LaunchConfiguration("held_grasp_visual_verification")
    auxiliary_nice = LaunchConfiguration("auxiliary_nice")
    auxiliary_cpus = LaunchConfiguration("auxiliary_cpus")
    safety_core_placement = LaunchConfiguration("safety_core_placement")
    readiness_timeout_s = LaunchConfiguration("readiness_timeout_s")
    readiness_settle_s = LaunchConfiguration("readiness_settle_s")
    planner_node_action_name = LaunchConfiguration("planner_node_action_name")
    scene_detect_action = LaunchConfiguration("scene_detect_action")
    scene_get_graph_service = LaunchConfiguration("scene_get_graph_service")
    rviz = LaunchConfiguration("rviz")

    auxiliary_prefix = PythonExpression(
        [
            "('taskset -c ' + '",
            auxiliary_cpus,
            "' + ' ' if '",
            auxiliary_cpus,
            "' else '') + 'nice -n ' + str(int('",
            auxiliary_nice,
            "'))",
        ]
    )
    safety_core_disabled = PythonExpression(
        [
            "'1' if str('",
            safety_core_placement,
            "').strip().lower() in ('disabled', 'off', 'false', 'none') else '0'",
        ]
    )
    shared_config_dir = PathJoinSubstitution([FindPackageShare("embodied_bringup"), "config"])
    safety_core_env = {
        "EMBODIED_DISABLE_SAFETY_CORE_PLACEMENT": safety_core_disabled,
        "EMBODIED_SAFETY_CPU": safety_core_placement,
    }

    sim_node = Node(
        package="embodied_sim",
        executable="sim_node",
        name="sim_node",
        output="screen",
        emulate_tty=True,
        additional_env=safety_core_env,
        parameters=[
            {
                "scenario": scenario,
                "seed": seed,
                "headless": headless,
                "viewer": viewer,
                "eval_mode": eval_mode,
                "rtf": rtf,
                "camera_rate": camera_rate,
                "camera_width": camera_width,
                "camera_height": camera_height,
                "config_dir": config_dir,
                "use_sim_time": False,
            }
        ],
    )
    safety_monitor_node = Node(
        package="embodied_motion",
        executable="safety_monitor_node",
        name="safety_monitor_node",
        output="screen",
        emulate_tty=True,
        additional_env=safety_core_env,
        parameters=[{"config_dir": config_dir, "use_sim_time": False}],
    )
    motion_service_node = Node(
        package="embodied_motion",
        executable="motion_service_node",
        name="motion_service_node",
        output="screen",
        emulate_tty=True,
        prefix=auxiliary_prefix,
        parameters=[{"config_dir": config_dir, "use_sim_time": False}],
    )
    perception_node = Node(
        package="embodied_perception",
        executable="perception_node",
        name="perception_node",
        output="screen",
        emulate_tty=True,
        prefix=auxiliary_prefix,
        parameters=[
            {
                "config_dir": config_dir,
                "model_root": model_root,
                "resource_profile": resource_profile,
                "debug_image_enabled": False,
                "default_timeout_s": perception_timeout,
                "use_sim_time": False,
            }
        ],
    )
    scene_node = Node(
        package="embodied_scene",
        executable="scene_node",
        name="scene_node",
        output="screen",
        emulate_tty=True,
        prefix=auxiliary_prefix,
        parameters=[
            {
                "config_dir": config_dir,
                "resource_profile": resource_profile,
                "detect_action": scene_detect_action,
                "get_graph_service": scene_get_graph_service,
                "perception_timeout_s": scene_timeout,
                "observation_wait_timeout_s": observation_wait_timeout,
                "action_result_timeout_margin_s": action_result_timeout_margin_s,
                "use_sim_time": False,
            }
        ],
    )
    skill_server_node = Node(
        package="embodied_skills",
        executable="skill_server_node",
        name="skill_server_node",
        output="screen",
        emulate_tty=True,
        prefix=auxiliary_prefix,
        parameters=[
            {
                "config_dir": config_dir,
                "enable_trace": enable_trace,
                "use_sim_time": False,
            }
        ],
    )
    task_planner_node = Node(
        package="embodied_task_planning",
        executable="task_planner_node",
        name="task_planner_node",
        output="screen",
        emulate_tty=True,
        prefix=auxiliary_prefix,
        parameters=[
            {
                "config_dir": config_dir,
                "action_name": planner_node_action_name,
                "model": planner_model,
                "expected_digest": planner_expected_digest,
                "timeout_s": planner_timeout_s,
                "keep_alive": planner_keep_alive,
                "num_thread": planner_num_thread,
                "trace_enabled": enable_trace,
                "use_sim_time": False,
            }
        ],
    )
    executive_node = Node(
        package="embodied_executive",
        executable="executive_node",
        name="executive_node",
        output="screen",
        emulate_tty=True,
        prefix=auxiliary_prefix,
        parameters=[
            {
                "config_dir": config_dir,
                "tick_period_s": executive_tick_period_s,
                "trace_enabled": enable_trace,
                "held_grasp_visual_verification": held_grasp_visual_verification,
                "use_sim_time": False,
            }
        ],
    )
    readiness_node = Node(
        package="embodied_bringup",
        executable="system_readiness_probe",
        name="system_readiness_node",
        output="screen",
        emulate_tty=True,
        prefix=auxiliary_prefix,
        parameters=[
            {
                "readiness_timeout_s": readiness_timeout_s,
                "settle_s": readiness_settle_s,
                "use_sim_time": False,
            }
        ],
    )
    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        name="sim_rviz",
        output="screen",
        arguments=[
            "-d",
            PathJoinSubstitution([FindPackageShare("embodied_bringup"), "/rviz/sim.rviz"]),
        ],
        parameters=[{"use_sim_time": True}],
        condition=IfCondition(rviz),
    )

    arguments = [
        DeclareLaunchArgument("scenario", default_value="basic_pick_place"),
        DeclareLaunchArgument("seed", default_value="1001"),
        DeclareLaunchArgument("headless", default_value="true"),
        DeclareLaunchArgument("viewer", default_value="false"),
        DeclareLaunchArgument("eval_mode", default_value="false"),
        DeclareLaunchArgument("rtf", default_value="1.0"),
        DeclareLaunchArgument("camera_rate", default_value="0.25"),
        DeclareLaunchArgument("camera_width", default_value="640"),
        DeclareLaunchArgument("camera_height", default_value="480"),
        DeclareLaunchArgument("config_dir", default_value=shared_config_dir),
        DeclareLaunchArgument("model_root", default_value=""),
        DeclareLaunchArgument("resource_profile", default_value="cpu_only"),
        DeclareLaunchArgument("planner_model", default_value="qwen2.5:1.5b-instruct"),
        DeclareLaunchArgument("planner_expected_digest", default_value=""),
        DeclareLaunchArgument("planner_timeout_s", default_value="300.0"),
        DeclareLaunchArgument("planner_keep_alive", default_value="0s"),
        DeclareLaunchArgument("planner_num_thread", default_value="-1"),
        DeclareLaunchArgument("perception_timeout", default_value="420.0"),
        DeclareLaunchArgument("scene_timeout", default_value="420.0"),
        DeclareLaunchArgument("observation_wait_timeout", default_value="60.0"),
        DeclareLaunchArgument("action_result_timeout_margin_s", default_value="10.0"),
        DeclareLaunchArgument("enable_trace", default_value="true"),
        DeclareLaunchArgument("executive_tick_period_s", default_value="0.02"),
        DeclareLaunchArgument("held_grasp_visual_verification", default_value="config"),
        DeclareLaunchArgument("auxiliary_nice", default_value="10"),
        DeclareLaunchArgument("auxiliary_cpus", default_value=_default_auxiliary_cpus()),
        DeclareLaunchArgument("safety_core_placement", default_value="auto"),
        DeclareLaunchArgument("readiness_timeout_s", default_value="120.0"),
        DeclareLaunchArgument("readiness_settle_s", default_value="1.5"),
        DeclareLaunchArgument("planner_node_action_name", default_value=""),
        DeclareLaunchArgument("scene_detect_action", default_value=""),
        DeclareLaunchArgument("scene_get_graph_service", default_value=""),
        DeclareLaunchArgument("rviz", default_value="false"),
    ]
    return LaunchDescription(
        [
            *arguments,
            LogInfo(
                condition=IfCondition(
                    PythonExpression(["'", viewer, "' == 'true' or '", headless, "' == 'false'"])
                ),
                msg=(
                    "Interactive MuJoCo viewer is unavailable in the validated headless "
                    "environment; sim_node continues with headless EGL RGB-D rendering."
                ),
            ),
            sim_node,
            safety_monitor_node,
            motion_service_node,
            perception_node,
            scene_node,
            skill_server_node,
            task_planner_node,
            executive_node,
            readiness_node,
            rviz_node,
        ]
    )
