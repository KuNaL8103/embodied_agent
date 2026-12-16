"""ROS 2 environment diagnostic node used by the Task 1 dependency smoke test.

This is an environment/installation probe, not a robotics capability node. It
verifies rclpy initialization, publisher/subscriber communication, clean
shutdown, and that a venv-only dependency (pydantic) is importable when the
node is launched through ``ros2 run``.
"""

import json
import sys
import time

import pydantic
import rclpy
from rclpy.node import Node
from std_msgs.msg import String

TOPIC = "/embodied/env_probe"


class EnvProbe(Node):
    def __init__(self) -> None:
        super().__init__("embodied_env_probe")
        self.payload = {
            "pydantic_version": pydantic.__version__,
            "pydantic_file": str(pydantic.__file__),
            "python_executable": sys.executable,
            "python_prefix": sys.prefix,
            "rclpy_file": str(rclpy.__file__),
        }
        self.received = None
        self._publisher = self.create_publisher(String, TOPIC, 10)
        self._subscription = self.create_subscription(String, TOPIC, self._on_message, 10)
        self._timer = self.create_timer(0.2, self._publish)
        self._start = time.monotonic()

    def _publish(self) -> None:
        message = String()
        message.data = json.dumps(self.payload, sort_keys=True)
        self._publisher.publish(message)

    def _on_message(self, message: String) -> None:
        try:
            parsed = json.loads(message.data)
        except json.JSONDecodeError:
            return
        if parsed == self.payload:
            self.received = parsed

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self._start


def main(args=None) -> int:
    rclpy.init(args=args)
    node = EnvProbe()
    ok = False
    try:
        deadline = time.monotonic() + 20.0
        while rclpy.ok() and node.received is None and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
        ok = node.received is not None
    finally:
        status = "PASS" if ok else "FAIL"
        result = {
            "status": status,
            "topic": TOPIC,
            "elapsed_sec": round(node.elapsed, 3),
            **node.payload,
        }
        print("ENV_PROBE_RESULT " + json.dumps(result, sort_keys=True), flush=True)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
