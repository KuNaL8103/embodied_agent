"""Unit tests for pure environment configuration helpers (Task 1 scaffolding)."""

from __future__ import annotations

import pytest

from embodied_bringup.env_utils import (
    EXPECTED_LOCAL_DISCOVERY_RANGE,
    evaluate_environment,
    is_project_venv,
    parse_python_version,
)

pytestmark = pytest.mark.unit


def test_parse_python_version_valid():
    assert parse_python_version("3.12.3") == (3, 12)
    assert parse_python_version("3.12") == (3, 12)
    assert parse_python_version("4.0.0") == (4, 0)


@pytest.mark.parametrize("value", ["", "3", "abc.12", "3.x"])
def test_parse_python_version_invalid(value):
    with pytest.raises(ValueError):
        parse_python_version(value)


def test_is_project_venv():
    assert is_project_venv("/home/user/project/.venv", "/usr")
    assert not is_project_venv("/usr", "/usr")
    assert not is_project_venv("", "/usr")
    assert not is_project_venv("/usr/local", "/usr")


def _good_environment() -> dict[str, str]:
    return {
        "ROS_DISTRO": "jazzy",
        "ROS_AUTOMATIC_DISCOVERY_RANGE": EXPECTED_LOCAL_DISCOVERY_RANGE,
        "PYTHONNOUSERSITE": "1",
        "AMENT_PREFIX_PATH": "/opt/ros/jazzy",
    }


def test_evaluate_environment_all_checks_pass():
    report = evaluate_environment(
        _good_environment(),
        python_version="3.12.3",
        sys_prefix="/opt/project/.venv",
        sys_base_prefix="/usr",
    )
    assert report["ok"] is True
    assert report["issues"] == []
    assert all(report["checks"].values())


@pytest.mark.parametrize(
    ("mutate", "failed_check"),
    [
        (lambda env: env.update(ROS_DISTRO="humble"), "ros_jazzy_sourced"),
        (lambda env: env.update(ROS_AUTOMATIC_DISCOVERY_RANGE="SUBNET"), "local_ros_discovery"),
        (lambda env: env.pop("PYTHONNOUSERSITE"), "python_no_user_site"),
        (lambda env: env.pop("AMENT_PREFIX_PATH"), "ament_prefix_path_set"),
    ],
)
def test_evaluate_environment_reports_bad_env(mutate, failed_check):
    env = _good_environment()
    mutate(env)
    report = evaluate_environment(
        env,
        python_version="3.12.3",
        sys_prefix="/opt/project/.venv",
        sys_base_prefix="/usr",
    )
    assert report["ok"] is False
    assert report["checks"][failed_check] is False
    assert any(failed_check.split("_")[0] in issue.lower() or issue for issue in report["issues"])


def test_evaluate_environment_rejects_non_venv_and_wrong_python():
    report = evaluate_environment(
        _good_environment(),
        python_version="3.11.9",
        sys_prefix="/usr",
        sys_base_prefix="/usr",
    )
    assert report["ok"] is False
    assert report["checks"]["python_3_12"] is False
    assert report["checks"]["project_venv_active"] is False
    assert len(report["issues"]) == 2
