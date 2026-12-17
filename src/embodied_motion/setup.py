from setuptools import find_packages, setup

package_name = "embodied_motion"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (
            "share/" + package_name + "/config",
            ["config/motion.yaml", "config/safety.yaml"],
        ),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="embodied_agent maintainers",
    maintainer_email="maintainer@embodied-agent.local",
    description=(
        "Kinematics, inverse kinematics, isolated collision-aware planning scene, "
        "OMPL motion planning, TOPPRA trajectory timing, trajectory execution client, "
        "independent safety monitor, and motion ROS services."
    ),
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "motion_service_node = embodied_motion.motion_service_node:main",
            "safety_monitor_node = embodied_motion.safety_monitor_node:main",
        ],
    },
)
