"""Evaluator-side client for the privileged ground-truth ROS 2 service.

This module is part of the isolated evaluator boundary (D7) and must only be
used by evaluation tooling with explicit ``eval_mode=true``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any


@dataclass
class GroundTruthResult:
    success: bool
    message: str
    object_ids: list[str]
    labels: list[str]
    poses: list[dict[str, Any]]


class GroundTruthClient:
    """Thin synchronous wrapper around the ``/sim_eval/get_ground_truth`` service."""

    def __init__(self, node: Any, service_name: str = "/sim_eval/get_ground_truth") -> None:
        from embodied_interfaces.srv import GetGroundTruth

        self.node = node
        self.service_name = service_name
        self._service_type = GetGroundTruth
        self.client = node.create_client(GetGroundTruth, service_name)

    def available(self, timeout_s: float = 1.0) -> bool:
        return bool(self.client.wait_for_service(timeout_sec=float(timeout_s)))

    def call(
        self,
        object_ids: list[str] | None = None,
        *,
        timeout_s: float = 5.0,
        spin: bool = True,
    ) -> GroundTruthResult:
        request = self._service_type.Request()
        request.object_ids = list(object_ids or [])
        future = self.client.call_async(request)
        deadline = time.monotonic() + float(timeout_s)
        while not future.done():
            if time.monotonic() > deadline:
                return GroundTruthResult(False, "ground-truth service call timed out", [], [], [])
            if spin:
                import rclpy

                rclpy.spin_once(self.node, timeout_sec=0.02)
            else:
                time.sleep(0.005)
        try:
            response = future.result()
        except Exception as exc:  # noqa: BLE001
            return GroundTruthResult(
                False, f"ground-truth service call failed: {type(exc).__name__}: {exc}", [], [], []
            )
        poses = []
        for pose in response.poses:
            poses.append(
                {
                    "position_m": [
                        float(pose.position.x),
                        float(pose.position.y),
                        float(pose.position.z),
                    ],
                    "orientation_xyzw": [
                        float(pose.orientation.x),
                        float(pose.orientation.y),
                        float(pose.orientation.z),
                        float(pose.orientation.w),
                    ],
                }
            )
        return GroundTruthResult(
            success=bool(response.success),
            message=str(response.message),
            object_ids=[str(v) for v in response.object_ids],
            labels=[str(v) for v in response.labels],
            poses=poses,
        )

    def destroy(self) -> None:
        try:
            self.node.destroy_client(self.client)
        except Exception:  # noqa: BLE001
            pass
