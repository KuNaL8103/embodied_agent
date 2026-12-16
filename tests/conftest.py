"""Pytest configuration for repository-level Task 1 tests."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Make ROS package sources importable for metadata/import scaffolding tests
# without requiring a prior colcon build. colcon tests still validate installed
# workspace discovery separately.
for package_dir in sorted((ROOT / "src").iterdir()):
    if package_dir.is_dir() and (package_dir / "package.xml").is_file():
        path = str(package_dir)
        if path not in sys.path:
            sys.path.append(path)
