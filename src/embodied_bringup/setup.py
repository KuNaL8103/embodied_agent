from setuptools import find_packages, setup

package_name = "embodied_bringup"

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
    description="Launch files, system configuration, visualization, and future user-facing command-line interface (scaffold in Task 1, plus the environment diagnostic probe node).",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "env_probe = embodied_bringup.env_probe:main",
        ],
    },
)
