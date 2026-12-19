from pathlib import Path

from setuptools import find_packages, setup

package_name = "embodied_scene"

_PACKAGE_ROOT = Path(__file__).resolve().parent
_CONFIG_DIR = _PACKAGE_ROOT / "config"
_config_files = []
if _CONFIG_DIR.is_dir() and (_CONFIG_DIR / "scene.yaml").is_file():
    _config_files = ["config/scene.yaml"]

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/config", _config_files),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="embodied_agent maintainers",
    maintainer_email="maintainer@embodied-agent.local",
    description=(
        "Calibrated RGB-D back-projection, instance point-cloud extraction, table/support "
        "plane estimation, 3D object localization and geometry, depth-based unknown obstacle "
        "discovery, semantic consistency filtering, persistent 3D object tracking, deterministic "
        "robot-centric spatial reasoning, typed scene graphs, collision-scene conversion, and "
        "the event-driven ROS 2 scene_node."
    ),
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "scene_node = embodied_scene.scene_node:main",
        ],
    },
)
