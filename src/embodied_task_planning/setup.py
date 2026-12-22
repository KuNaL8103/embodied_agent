from setuptools import find_packages, setup

package_name = "embodied_task_planning"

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
        "Local Ollama LLM structured symbolic planning with deterministic scene grounding, "
        "catalog validation, ambiguity handling, bounded repair and ROS 2 PlanTask action."
    ),
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "task_planner_node = embodied_task_planning.planner_node:main",
        ],
    },
)
