from pathlib import Path

from setuptools import find_packages, setup

package_name = "embodied_perception"

_PACKAGE_ROOT = Path(__file__).resolve().parent
_CONFIG_DIR = _PACKAGE_ROOT / "config"
_config_files = []
if _CONFIG_DIR.is_dir():
    _config_files = [
        str(path.relative_to(_PACKAGE_ROOT))
        for path in [(_CONFIG_DIR / "perception.yaml")]
        if path.is_file()
    ]
    _config_files.extend(
        str(path.relative_to(_PACKAGE_ROOT))
        for path in sorted((_CONFIG_DIR / "profiles").glob("*.yaml"))
    )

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
        "Open-vocabulary visual perception: Grounding DINO Tiny detection, SAM 2.1 "
        "instance segmentation, query processing, duplicate suppression, deterministic "
        "color classification, ambiguity reporting, mask encoding, RGB-D observation "
        "buffering, isolated inference worker, and event-driven ROS 2 perception node."
    ),
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "perception_node = embodied_perception.perception_node:main",
        ],
    },
)
