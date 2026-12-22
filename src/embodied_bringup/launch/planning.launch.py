"""Launch the local symbolic task-planner node."""

from __future__ import annotations

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    arguments = [
        DeclareLaunchArgument("config_dir", default_value=""),
        DeclareLaunchArgument("planning_config", default_value=""),
        DeclareLaunchArgument("action_name", default_value=""),
        DeclareLaunchArgument("scene_graph_topic", default_value=""),
        DeclareLaunchArgument("get_graph_service", default_value=""),
        DeclareLaunchArgument("ollama_endpoint", default_value=""),
        DeclareLaunchArgument("model", default_value=""),
        DeclareLaunchArgument("expected_digest", default_value=""),
        DeclareLaunchArgument("timeout_s", default_value="-1.0"),
        DeclareLaunchArgument("num_thread", default_value="-1"),
        DeclareLaunchArgument("keep_alive", default_value=""),
        DeclareLaunchArgument("reject_recorded_scene", default_value="false"),
        DeclareLaunchArgument("trace_enabled", default_value="true"),
    ]
    return LaunchDescription(
        [
            *arguments,
            Node(
                package="embodied_task_planning",
                executable="task_planner_node",
                name="task_planner_node",
                output="screen",
                emulate_tty=True,
                parameters=[
                    {
                        "config_dir": LaunchConfiguration("config_dir"),
                        "planning_config": LaunchConfiguration("planning_config"),
                        "action_name": LaunchConfiguration("action_name"),
                        "scene_graph_topic": LaunchConfiguration("scene_graph_topic"),
                        "get_graph_service": LaunchConfiguration("get_graph_service"),
                        "ollama_endpoint": LaunchConfiguration("ollama_endpoint"),
                        "model": LaunchConfiguration("model"),
                        "expected_digest": LaunchConfiguration("expected_digest"),
                        "timeout_s": LaunchConfiguration("timeout_s"),
                        "num_thread": LaunchConfiguration("num_thread"),
                        "keep_alive": LaunchConfiguration("keep_alive"),
                        "reject_recorded_scene": LaunchConfiguration("reject_recorded_scene"),
                        "trace_enabled": LaunchConfiguration("trace_enabled"),
                        "use_sim_time": False,
                    }
                ],
            ),
        ]
    )
