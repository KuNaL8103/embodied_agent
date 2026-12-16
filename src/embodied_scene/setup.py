from setuptools import find_packages, setup

package_name = "embodied_scene"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="embodied_agent maintainers",
    maintainer_email="maintainer@embodied-agent.local",
    description="RGB-D reconstruction, 3D localization, object tracking, geometric estimation, spatial relationships, and structured scene graphs (scaffold; functionality planned).",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [],
    },
)
