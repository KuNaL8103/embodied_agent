from setuptools import find_packages, setup

package_name = "embodied_skills"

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
        "Perception-driven geometric grasp synthesis and reusable autonomous manipulation "
        "skills (reach, grasp, pick, place, release, retreat, push, stack, perception pose, home) "
        "with ROS 2 ExecuteSkill action integration."
    ),
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "skill_server_node = embodied_skills.skill_node:main",
        ],
    },
)
