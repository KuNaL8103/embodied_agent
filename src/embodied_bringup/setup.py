from pathlib import Path

from setuptools import find_packages, setup

package_name = "embodied_bringup"

_PACKAGE_ROOT = Path(__file__).resolve().parent
_CONFIG_DIR = _PACKAGE_ROOT / "config"
_config_files = []
_profile_files = []
_scenario_files = []
if _CONFIG_DIR.is_dir():
    _config_files.extend(
        str(path.relative_to(_PACKAGE_ROOT)) for path in sorted(_CONFIG_DIR.glob("*.yaml"))
    )
    _profile_files.extend(
        str(path.relative_to(_PACKAGE_ROOT))
        for path in sorted((_CONFIG_DIR / "profiles").glob("*.yaml"))
    )
    _scenario_files.extend(
        str(path.relative_to(_PACKAGE_ROOT))
        for path in sorted((_CONFIG_DIR / "scenarios").glob("*.yaml"))
    )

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
                "launch/system.launch.py",
            ],
        ),
        ("share/embodied_bringup/rviz", ["rviz/sim.rviz"]),
        ("share/embodied_bringup/config", _config_files),
        ("share/embodied_bringup/config/profiles", _profile_files),
        ("share/embodied_bringup/config/scenarios", _scenario_files),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="embodied_agent maintainers",
    maintainer_email="maintainer@embodied-agent.local",
    description=(
        "Launch files for simulation, motion planning, perception, scene understanding, "
        "skills, symbolic planning, executive and unified full-system bringup, readiness "
        "probe, installed configuration, RViz configuration, and environment diagnostic probe."
    ),
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "env_probe = embodied_bringup.env_probe:main",
            "system_readiness_probe = embodied_bringup.system_readiness:main",
        ],
    },
)
