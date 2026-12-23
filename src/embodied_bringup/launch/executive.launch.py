"""Launch the reactive behavior-tree executive node."""

from __future__ import annotations

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    arguments = [
        DeclareLaunchArgument("config_dir", default_value=""),
        DeclareLaunchArgument("executive_config", default_value=""),
        DeclareLaunchArgument("action_name", default_value=""),
        DeclareLaunchArgument("status_topic", default_value=""),
        DeclareLaunchArgument("bt_snapshot_service", default_value=""),
        DeclareLaunchArgument("task_planner_action", default_value=""),
        DeclareLaunchArgument("scene_update_action", default_value=""),
        DeclareLaunchArgument("scene_graph_topic", default_value=""),
        DeclareLaunchArgument("scene_get_graph_service", default_value=""),
        DeclareLaunchArgument("skill_action", default_value=""),
        DeclareLaunchArgument("skill_state_service", default_value=""),
        DeclareLaunchArgument("safety_status_topic", default_value=""),
        DeclareLaunchArgument("safety_monitor_status_topic", default_value=""),
        DeclareLaunchArgument("diagnostics_topic", default_value=""),
        DeclareLaunchArgument("tick_period_s", default_value="-1.0"),
        DeclareLaunchArgument("status_publish_period_s", default_value="-1.0"),
        DeclareLaunchArgument("trace_enabled", default_value="true"),
    ]
    return LaunchDescription(
        [
            *arguments,
            Node(
                package="embodied_executive",
                executable="executive_node",
                name="executive_node",
                output="screen",
                emulate_tty=True,
                parameters=[
                    {
                        "config_dir": LaunchConfiguration("config_dir"),
                        "executive_config": LaunchConfiguration("executive_config"),
                        "action_name": LaunchConfiguration("action_name"),
                        "status_topic": LaunchConfiguration("status_topic"),
                        "bt_snapshot_service": LaunchConfiguration("bt_snapshot_service"),
                        "task_planner_action": LaunchConfiguration("task_planner_action"),
                        "scene_update_action": LaunchConfiguration("scene_update_action"),
                        "scene_graph_topic": LaunchConfiguration("scene_graph_topic"),
                        "scene_get_graph_service": LaunchConfiguration("scene_get_graph_service"),
                        "skill_action": LaunchConfiguration("skill_action"),
                        "skill_state_service": LaunchConfiguration("skill_state_service"),
                        "safety_status_topic": LaunchConfiguration("safety_status_topic"),
                        "safety_monitor_status_topic": LaunchConfiguration(
                            "safety_monitor_status_topic"
                        ),
                        "diagnostics_topic": LaunchConfiguration("diagnostics_topic"),
                        "tick_period_s": LaunchConfiguration("tick_period_s"),
                        "status_publish_period_s": LaunchConfiguration("status_publish_period_s"),
                        "trace_enabled": LaunchConfiguration("trace_enabled"),
                        "use_sim_time": False,
                    }
                ],
            ),
        ]
    )
