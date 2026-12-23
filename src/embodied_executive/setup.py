from setuptools import find_packages, setup

package_name = "embodied_executive"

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
    description=(
        "Reactive behavior-tree executive coordinating validated symbolic planning, "
        "scene observation and manipulation skills with bounded recovery, cancellation, "
        "goal verification, structured tracing and ROS 2 ExecuteInstruction integration."
    ),
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "executive_node = embodied_executive.executive_node:main",
        ],
    },
)
