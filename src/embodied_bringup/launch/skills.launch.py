"""Launch the simulation, perception, scene, motion and skill-server stack."""

from __future__ import annotations

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:
    arguments = [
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
        DeclareLaunchArgument("perception_config", default_value=""),
        DeclareLaunchArgument("scene_config", default_value=""),
        DeclareLaunchArgument("skills_config", default_value=""),
        DeclareLaunchArgument("model_root", default_value=""),
        DeclareLaunchArgument("resource_profile", default_value="cpu_only"),
        DeclareLaunchArgument("debug_image", default_value="false"),
        DeclareLaunchArgument("perception_timeout", default_value="-1.0"),
        DeclareLaunchArgument("scene_timeout", default_value="-1.0"),
        DeclareLaunchArgument("observation_wait_timeout", default_value="-1.0"),
        DeclareLaunchArgument("enable_trace", default_value="true"),
        DeclareLaunchArgument("rviz", default_value="false"),
    ]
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
    perception_config = LaunchConfiguration("perception_config")
    scene_config = LaunchConfiguration("scene_config")
    skills_config = LaunchConfiguration("skills_config")
    model_root = LaunchConfiguration("model_root")
    resource_profile = LaunchConfiguration("resource_profile")
    debug_image = LaunchConfiguration("debug_image")
    perception_timeout = LaunchConfiguration("perception_timeout")
    scene_timeout = LaunchConfiguration("scene_timeout")
    observation_wait_timeout = LaunchConfiguration("observation_wait_timeout")
    enable_trace = LaunchConfiguration("enable_trace")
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
    perception_node = Node(
        package="embodied_perception",
        executable="perception_node",
        name="perception_node",
        output="screen",
        emulate_tty=True,
        parameters=[
            {
                "config_dir": config_dir,
                "perception_config": perception_config,
                "model_root": model_root,
                "resource_profile": resource_profile,
                "debug_image_enabled": debug_image,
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
        parameters=[
            {
                "config_dir": config_dir,
                "perception_config": perception_config,
                "scene_config": scene_config,
                "resource_profile": resource_profile,
                "perception_timeout_s": scene_timeout,
                "observation_wait_timeout_s": observation_wait_timeout,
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
        parameters=[{"config_dir": config_dir, "use_sim_time": False}],
    )
    motion_service_node = Node(
        package="embodied_motion",
        executable="motion_service_node",
        name="motion_service_node",
        output="screen",
        emulate_tty=True,
        parameters=[{"config_dir": config_dir, "use_sim_time": False}],
    )
    skill_server_node = Node(
        package="embodied_skills",
        executable="skill_server_node",
        name="skill_server_node",
        output="screen",
        emulate_tty=True,
        parameters=[
            {
                "config_dir": config_dir,
                "skills_config": skills_config,
                "enable_trace": enable_trace,
                "use_sim_time": False,
            }
        ],
    )
    rviz_config = [FindPackageShare("embodied_bringup"), "/rviz/sim.rviz"]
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
            rviz_node,
        ]
    )
