"""Launch sim_node, the independent safety monitor, and the motion service node."""

from __future__ import annotations

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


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
    motion_config = LaunchConfiguration("motion_config")
    safety_config = LaunchConfiguration("safety_config")
    rviz = LaunchConfiguration("rviz")

    sim_node = Node(
        package="embodied_sim",
        executable="sim_node",
        name="sim_node",
        output="screen",
        emulate_tty=True,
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
        parameters=[
            {
                "config_dir": config_dir,
                "safety_config": safety_config,
                "use_sim_time": False,
            }
        ],
    )
    motion_service_node = Node(
        package="embodied_motion",
        executable="motion_service_node",
        name="motion_service_node",
        output="screen",
        emulate_tty=True,
        parameters=[
            {
                "config_dir": config_dir,
                "motion_config": motion_config,
                "use_sim_time": False,
            }
        ],
    )
    rviz_config = [
        FindPackageShare("embodied_bringup"),
        "/rviz/sim.rviz",
    ]
    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        name="sim_rviz",
        output="screen",
        arguments=["-d", rviz_config],
        parameters=[{"use_sim_time": True}],
        condition=IfCondition(rviz),
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument("scenario", default_value="basic_pick_place"),
            DeclareLaunchArgument("seed", default_value="1001"),
            DeclareLaunchArgument("headless", default_value="true"),
            DeclareLaunchArgument("viewer", default_value="false"),
            DeclareLaunchArgument("eval_mode", default_value="false"),
            DeclareLaunchArgument("rtf", default_value="1.0"),
            DeclareLaunchArgument("camera_rate", default_value="1.0"),
            DeclareLaunchArgument("camera_width", default_value="640"),
            DeclareLaunchArgument("camera_height", default_value="480"),
            DeclareLaunchArgument("config_dir", default_value=""),
            DeclareLaunchArgument("motion_config", default_value=""),
            DeclareLaunchArgument("safety_config", default_value=""),
            DeclareLaunchArgument("rviz", default_value="false"),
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
            rviz_node,
        ]
    )
