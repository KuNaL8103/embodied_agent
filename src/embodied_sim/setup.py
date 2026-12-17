from pathlib import Path

from setuptools import find_packages, setup

package_name = "embodied_sim"

_CONFIG_DIR = Path(__file__).resolve().parent / "config"
_config_files = [
    str(path.relative_to(Path(__file__).resolve().parent))
    for path in sorted(_CONFIG_DIR.glob("*.yaml"))
]
_scenario_files = [
    str(path.relative_to(Path(__file__).resolve().parent))
    for path in sorted((_CONFIG_DIR / "scenarios").glob("*.yaml"))
]

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/embodied_sim/config", _config_files),
        ("share/embodied_sim/config/scenarios", _scenario_files),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="embodied_agent maintainers",
    maintainer_email="maintainer@embodied-agent.local",
    description="MuJoCo Franka Panda tabletop simulation, seeded scenario generation, calibrated RGB-D camera rendering, TF/ROS 2 integration, trajectory and gripper controllers, contact safety monitoring, and privileged evaluation boundary.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "sim_node = embodied_sim.sim_node:main",
        ],
    },
)
