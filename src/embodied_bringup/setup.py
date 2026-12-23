from setuptools import find_packages, setup

package_name = "embodied_bringup"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (
            "share/embodied_bringup/launch",
            [
                "launch/sim.launch.py",
                "launch/motion.launch.py",
                "launch/perception.launch.py",
                "launch/scene.launch.py",
                "launch/skills.launch.py",
                "launch/planning.launch.py",
                "launch/executive.launch.py",
            ],
        ),
        ("share/embodied_bringup/rviz", ["rviz/sim.rviz"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="embodied_agent maintainers",
    maintainer_email="maintainer@embodied-agent.local",
    description="Launch files for simulation, motion planning, and perception, RViz configuration, system configuration, and environment diagnostic probe node for the embodied_agent robotics stack.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "env_probe = embodied_bringup.env_probe:main",
        ],
    },
)
