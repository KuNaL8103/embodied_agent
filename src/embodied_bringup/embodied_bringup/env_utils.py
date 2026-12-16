"""Pure helpers for validating the project's ROS 2 and Python environment configuration."""

from __future__ import annotations

from collections.abc import Mapping

EXPECTED_ROS_DISTRO = "jazzy"
EXPECTED_PYTHON_MINOR = (3, 12)
EXPECTED_LOCAL_DISCOVERY_RANGE = "LOCALHOST"


def parse_python_version(version: str) -> tuple[int, int]:
    """Parse a ``major.minor[.patch]`` Python version string into (major, minor)."""
    parts = version.strip().split(".")
    if len(parts) < 2:
        raise ValueError(f"invalid Python version string: {version!r}")
    try:
        return int(parts[0]), int(parts[1])
    except ValueError as exc:
        raise ValueError(f"invalid Python version string: {version!r}") from exc


def is_project_venv(prefix: str, base_prefix: str) -> bool:
    """Return True when the interpreter is running from a virtual environment."""
    if not prefix or not base_prefix:
        return False
    normalized_prefix = prefix.rstrip("/")
    normalized_base = base_prefix.rstrip("/")
    if normalized_prefix in {"", "/usr", "/usr/local"}:
        return False
    return normalized_prefix != normalized_base


def evaluate_environment(
    environ: Mapping[str, str],
    *,
    python_version: str,
    sys_prefix: str,
    sys_base_prefix: str,
) -> dict:
    """Evaluate the required project environment settings.

    Returns a JSON-serializable report with individual checks and a top-level
    ``ok`` flag. This function is pure and does not inspect the live process or
    filesystem, which keeps it independently testable.
    """
    checks: dict[str, bool] = {}
    issues: list[str] = []

    try:
        version = parse_python_version(python_version)
        checks["python_3_12"] = version == EXPECTED_PYTHON_MINOR
    except ValueError:
        checks["python_3_12"] = False
    if not checks["python_3_12"]:
        issues.append(
            f"Python {EXPECTED_PYTHON_MINOR[0]}.{EXPECTED_PYTHON_MINOR[1]} is required (got {python_version})"
        )

    checks["ros_jazzy_sourced"] = environ.get("ROS_DISTRO") == EXPECTED_ROS_DISTRO
    if not checks["ros_jazzy_sourced"]:
        issues.append(
            f"ROS_DISTRO must be {EXPECTED_ROS_DISTRO!r} (got {environ.get('ROS_DISTRO')!r})"
        )

    checks["project_venv_active"] = is_project_venv(sys_prefix, sys_base_prefix)
    if not checks["project_venv_active"]:
        issues.append("The project virtual environment must be active")

    checks["python_no_user_site"] = environ.get("PYTHONNOUSERSITE") == "1"
    if not checks["python_no_user_site"]:
        issues.append("PYTHONNOUSERSITE=1 must be exported")

    discovery = environ.get("ROS_AUTOMATIC_DISCOVERY_RANGE")
    checks["local_ros_discovery"] = discovery == EXPECTED_LOCAL_DISCOVERY_RANGE
    if not checks["local_ros_discovery"]:
        issues.append(
            f"ROS_AUTOMATIC_DISCOVERY_RANGE must be {EXPECTED_LOCAL_DISCOVERY_RANGE!r} (got {discovery!r})"
        )

    checks["ament_prefix_path_set"] = bool(environ.get("AMENT_PREFIX_PATH"))
    if not checks["ament_prefix_path_set"]:
        issues.append("AMENT_PREFIX_PATH is not set; source ROS 2 setup.bash")

    return {
        "ok": all(checks.values()),
        "checks": checks,
        "issues": issues,
        "expected_python": f"{EXPECTED_PYTHON_MINOR[0]}.{EXPECTED_PYTHON_MINOR[1]}",
        "expected_ros_distro": EXPECTED_ROS_DISTRO,
    }
