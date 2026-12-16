# Test-only privileged boundary fixtures

These `.py.txt` files are **negative/positive static-checker fixtures only**.
They are isolated under `tests/fixtures/privileged/`, are not imported by tests or
runtime code, and are intentionally stored with a `.py.txt` suffix so they are
never collected as Python tests or installed as ROS package modules.

`tests/architecture/test_privileged_boundary.py` parses them with the AST-based
checker to prove that prohibited imports, service symbols, topic strings, and
privileged identifier references are detected while documentation/comments are
not falsely rejected. No fixture is used by the autonomous stack.
