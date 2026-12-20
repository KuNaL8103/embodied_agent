"""Evaluator-side client for the privileged ground-truth ROS 2 service.

This module is part of the isolated evaluator boundary (D7) and must only be
used by evaluation tooling with explicit ``eval_mode=true``.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any


def _stamp_seconds(stamp: Any) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


def _make_stamp(seconds: float) -> Any:
    from builtin_interfaces.msg import Time

    total_ns = max(0, int(round(float(seconds) * 1_000_000_000.0)))
    sec, nanosec = divmod(total_ns, 1_000_000_000)
    return Time(sec=int(sec), nanosec=int(nanosec))


@dataclass
class GroundTruthResult:
    success: bool
    message: str
    object_ids: list[str]
    labels: list[str]
    poses: list[dict[str, Any]]
    categories: list[str] = field(default_factory=list)
    colors: list[str] = field(default_factory=list)
    visibility_groups: list[str] = field(default_factory=list)
    visible_fractions: list[float] = field(default_factory=list)
    border_truncated: list[bool] = field(default_factory=list)
    mask_width: int = 0
    mask_height: int = 0
    instance_masks: list[dict[str, Any]] = field(default_factory=list)
    stamp_sim_s: float = 0.0
    frame_id: str = ""
    reset_generation: int = 0
    metadata: list[dict[str, Any]] = field(default_factory=list)
    target_regions: list[dict[str, Any]] = field(default_factory=list)

    def to_evaluation_snapshot(self) -> dict[str, Any]:
        objects: list[dict[str, Any]] = []
        for index, object_id in enumerate(self.object_ids):
            metadata = dict(self.metadata[index]) if index < len(self.metadata) else {}
            objects.append(
                {
                    "object_id": str(object_id),
                    "label": self.labels[index] if index < len(self.labels) else "",
                    "category": self.categories[index] if index < len(self.categories) else "",
                    "color": self.colors[index] if index < len(self.colors) else "",
                    "pose": (dict(self.poses[index]) if index < len(self.poses) else {}),
                    **metadata,
                }
            )
        return {
            "success": bool(self.success),
            "message": str(self.message),
            "stamp_sim_s": float(self.stamp_sim_s),
            "frame_id": str(self.frame_id),
            "reset_generation": int(self.reset_generation),
            "objects": objects,
            "target_regions": [dict(item) for item in self.target_regions],
        }

    def to_snapshot(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "message": self.message,
            "width": self.mask_width,
            "height": self.mask_height,
            "mask_width": self.mask_width,
            "mask_height": self.mask_height,
            "stamp_sim_s": self.stamp_sim_s,
            "frame_id": self.frame_id,
            "reset_generation": self.reset_generation,
            "objects": list(self.instance_masks),
        }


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
        include_instance_masks: bool = False,
        image_stamp_s: float | None = None,
        reset_generation: int | None = None,
    ) -> GroundTruthResult:
        request = self._service_type.Request()
        request.object_ids = list(object_ids or [])
        request.include_instance_masks = bool(include_instance_masks)
        if image_stamp_s is not None:
            request.image_stamp = _make_stamp(float(image_stamp_s))
            request.reset_generation = int(reset_generation or 0)
        else:
            request.reset_generation = int(reset_generation or 0)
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
                False,
                f"ground-truth service call failed: {type(exc).__name__}: {exc}",
                [],
                [],
                [],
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
        categories = list(getattr(response, "categories", []))
        colors = list(getattr(response, "colors", []))
        visibility_groups = list(getattr(response, "visibility_groups", []))
        visible_fractions = [float(v) for v in getattr(response, "visible_fraction", [])]
        border_truncated = [bool(v) for v in getattr(response, "border_truncated", [])]
        mask_width = int(getattr(response, "mask_width", 0))
        mask_height = int(getattr(response, "mask_height", 0))
        offsets = [int(v) for v in getattr(response, "mask_rle_offsets", [])]
        flat_counts = [int(v) for v in getattr(response, "mask_rle_counts", [])]
        instance_masks: list[dict[str, Any]] = []
        if include_instance_masks and offsets:
            for index, object_id in enumerate(response.object_ids):
                if index + 1 >= len(offsets):
                    break
                start = offsets[index]
                end = offsets[index + 1]
                instance_masks.append(
                    {
                        "object_id": str(object_id),
                        "label": str(response.labels[index])
                        if index < len(response.labels)
                        else "",
                        "category": categories[index] if index < len(categories) else "",
                        "color": colors[index] if index < len(colors) else "",
                        "visibility_group": (
                            visibility_groups[index]
                            if index < len(visibility_groups)
                            else "UNKNOWN"
                        ),
                        "visible_fraction": (
                            visible_fractions[index] if index < len(visible_fractions) else 0.0
                        ),
                        "border_truncated": (
                            border_truncated[index] if index < len(border_truncated) else False
                        ),
                        "mask_rle_counts": flat_counts[start:end],
                    }
                )
        metadata: list[dict[str, Any]] = []
        for raw in getattr(response, "object_metadata_json", []):
            try:
                parsed = json.loads(str(raw))
                metadata.append(dict(parsed) if isinstance(parsed, dict) else {})
            except (TypeError, ValueError):
                metadata.append({})
        target_regions: list[dict[str, Any]] = []
        for raw in getattr(response, "target_regions_json", []):
            try:
                parsed = json.loads(str(raw))
                if isinstance(parsed, dict):
                    target_regions.append(dict(parsed))
            except (TypeError, ValueError):
                continue
        return GroundTruthResult(
            success=bool(response.success),
            message=str(response.message),
            object_ids=[str(v) for v in response.object_ids],
            labels=[str(v) for v in response.labels],
            poses=poses,
            categories=categories,
            colors=colors,
            visibility_groups=visibility_groups,
            visible_fractions=visible_fractions,
            border_truncated=border_truncated,
            mask_width=mask_width,
            mask_height=mask_height,
            instance_masks=instance_masks,
            stamp_sim_s=_stamp_seconds(getattr(response, "stamp", None))
            if getattr(response, "stamp", None) is not None
            else 0.0,
            frame_id=str(getattr(response, "frame_id", "")),
            reset_generation=int(getattr(response, "reset_generation", 0)),
            metadata=metadata,
            target_regions=target_regions,
        )

    def destroy(self) -> None:
        try:
            self.node.destroy_client(self.client)
        except Exception:  # noqa: BLE001
            pass
