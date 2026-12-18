"""Isolated privileged ground-truth provider for evaluation (decision D7).

Only the independent evaluator and isolated physics-validation fixtures may use
this module. Autonomous packages are statically forbidden from importing
``embodied_sim.privileged`` and ordinary simulation interfaces never expose the
privileged object state provided here.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np

from ..camera import camera_pose_from_data
from ..sim_world import SimWorld
from ..transforms import quat_wxyz_to_xyzw


def _quat_wxyz_to_matrix(quat: np.ndarray) -> np.ndarray:
    w, x, y, z = (float(v) for v in quat)
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm <= 0.0:
        return np.eye(3)
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def _geom_surface_points(geom_type: int, size: np.ndarray) -> np.ndarray:
    import mujoco

    if geom_type == int(mujoco.mjtGeom.mjGEOM_BOX):
        sx, sy, sz = (float(v) for v in size[:3])
        return np.array(
            [
                [sx * ax, sy * ay, sz * az]
                for ax in (-1.0, 1.0)
                for ay in (-1.0, 1.0)
                for az in (-1.0, 1.0)
            ],
            dtype=float,
        )
    if geom_type == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
        radius, half_height = float(size[0]), float(size[1])
        angles = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
        points = []
        for z in (-half_height, half_height):
            for angle in angles:
                points.append([radius * math.cos(angle), radius * math.sin(angle), z])
        return np.asarray(points, dtype=float)
    if geom_type == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        radius = float(size[0])
        points = []
        for latitude in np.linspace(-math.pi / 2.0, math.pi / 2.0, 9):
            ring = max(1, int(round(16 * math.cos(latitude))))
            for longitude in np.linspace(0.0, 2.0 * math.pi, ring, endpoint=False):
                points.append(
                    [
                        radius * math.cos(latitude) * math.cos(longitude),
                        radius * math.cos(latitude) * math.sin(longitude),
                        radius * math.sin(latitude),
                    ]
                )
        return np.asarray(points, dtype=float)
    if geom_type == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
        radius, half_length = float(size[0]), float(size[1])
        points = []
        angles = np.linspace(0.0, 2.0 * math.pi, 20, endpoint=False)
        for z in np.linspace(-half_length, half_length, 5):
            for angle in angles:
                points.append([radius * math.cos(angle), radius * math.sin(angle), z])
        # End-cap rings.
        for sign in (-1.0, 1.0):
            for latitude in np.linspace(0.0, math.pi / 2.0, 5)[1:]:
                ring_radius = radius * math.cos(latitude)
                z = sign * (half_length + radius * math.sin(latitude))
                for angle in angles[::2]:
                    points.append([ring_radius * math.cos(angle), ring_radius * math.sin(angle), z])
        return np.asarray(points, dtype=float)
    if geom_type == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
        return _geom_surface_points(int(mujoco.mjtGeom.mjGEOM_SPHERE), np.array([max(size[:3])]))
    sx, sy, sz = (float(v) for v in max(size[:3], 0.001))
    return np.array(
        [
            [sx * ax, sy * ay, sz * az]
            for ax in (-1.0, 1.0)
            for ay in (-1.0, 1.0)
            for az in (-1.0, 1.0)
        ],
        dtype=float,
    )


def _encode_mask_rle(mask: np.ndarray) -> list[int]:
    flat = np.ascontiguousarray(mask, dtype=bool).reshape(-1)
    total = int(flat.size)
    if not flat.any():
        return []
    if flat.all():
        return [0, total]
    changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    boundaries = np.concatenate(([0], changes, [total]))
    runs = [int(v) for v in np.diff(boundaries)]
    counts = [0] + runs if bool(flat[0]) else runs
    return counts


class GroundTruthProvider:
    """Thin privileged view over a live SimWorld instance."""

    def __init__(
        self,
        world: SimWorld,
        snapshot_getter: Callable[[float, int], np.ndarray | None] | None = None,
    ) -> None:
        self._world = world
        self._snapshot_getter = snapshot_getter

    def get_ground_truth(self, object_ids: list[str] | None = None) -> dict[str, Any]:
        snapshot = self._world.ground_truth_snapshot(object_ids)
        for obj, scene_obj in zip(
            snapshot["objects"],
            [
                o
                for o in self._world.scenario.objects
                if not object_ids or o.object_id in set(object_ids)
            ],
            strict=False,
        ):
            obj["color"] = scene_obj.color_name
        return snapshot

    def object_pose(self, object_id: str) -> tuple[list[float], list[float]] | None:
        snapshot = self._world.ground_truth_snapshot([object_id])
        objects = snapshot["objects"]
        if not objects:
            return None
        pose = objects[0]["pose"]
        return pose["position_m"], pose["orientation_xyzw"]

    def object_state(self, object_id: str) -> dict[str, Any] | None:
        snapshot = self._world.ground_truth_snapshot([object_id])
        objects = snapshot["objects"]
        return objects[0] if objects else None

    # ------------------------------------------------------- instance masks
    def get_ground_truth_masks(
        self,
        object_ids: list[str] | None = None,
        *,
        image_stamp_s: float | None = None,
        reset_generation: int | None = None,
        snapshot_qpos: np.ndarray | None = None,
        include_regions: bool = True,
    ) -> dict[str, Any]:
        """Render visible instance masks at a frozen snapshot (evaluation only).

        Returns per-instance RLE masks and visibility classification for
        scenario objects (and optionally marked target regions). Requires the
        exact rendered observation snapshot when available.
        """

        import mujoco

        world = self._world
        qpos: np.ndarray | None = None
        matched_snapshot = False
        if snapshot_qpos is not None:
            qpos = np.asarray(snapshot_qpos, dtype=float).copy()
            matched_snapshot = True
        elif image_stamp_s is not None and self._snapshot_getter is not None:
            qpos = self._snapshot_getter(float(image_stamp_s), int(reset_generation or 0))
            if qpos is None:
                raise ValueError(
                    "no rendered observation snapshot available for stamp "
                    f"{float(image_stamp_s):.6f} generation {int(reset_generation or 0)}"
                )
            matched_snapshot = True
        elif image_stamp_s is not None:
            raise ValueError(
                "exact observation snapshot lookup is unavailable in this provider instance"
            )
        if qpos is None:
            qpos = np.asarray(world.data.qpos, dtype=float).copy()
        model = world.model
        scratch = mujoco.MjData(model)
        scratch.qpos[:] = qpos
        scratch.qvel[:] = 0.0
        scratch.time = (
            float(image_stamp_s)
            if image_stamp_s is not None
            else float(getattr(world, "sim_time_s", 0.0))
        )
        mujoco.mj_forward(model, scratch)
        height = int(world.camera_cfg.height)
        width = int(world.camera_cfg.width)
        calibration = world.calibration
        renderer = mujoco.Renderer(model, height=height, width=width)
        try:
            renderer.enable_segmentation_rendering()
            renderer.update_scene(scratch, camera=world.camera_cfg.camera_name)
            segmentation = np.asarray(renderer.render())
        finally:
            renderer.close()
        if (
            segmentation.ndim != 3
            or segmentation.shape[0] != height
            or segmentation.shape[1] != width
        ):
            raise ValueError(f"unexpected segmentation render shape {segmentation.shape}")
        segmentation_geom = segmentation[:, :, 0]
        camera_pose = camera_pose_from_data(model, scratch, world.robot_map.camera_id)

        entries: list[dict[str, Any]] = []
        for obj in world.scenario.objects:
            body_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, obj.object_id))
            if body_id < 0:
                continue
            entries.append(
                {
                    "object_id": obj.object_id,
                    "label": obj.label,
                    "category": obj.category,
                    "color": obj.color_name,
                    "is_region": False,
                    "static": bool(obj.static),
                    "body_id": body_id,
                    "body_name": obj.object_id,
                }
            )
        if include_regions:
            for region in world.scenario.target_regions:
                body_name = f"region_{region.name}"
                body_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name))
                if body_id < 0:
                    continue
                entries.append(
                    {
                        "object_id": body_name,
                        "label": f"marked region {region.name}",
                        "category": "marked_region",
                        "color": region.color_name,
                        "is_region": True,
                        "static": True,
                        "body_id": body_id,
                        "body_name": body_name,
                    }
                )
        requested = set(str(v) for v in object_ids) if object_ids else None
        results: list[dict[str, Any]] = []
        for entry in entries:
            if requested is not None and entry["object_id"] not in requested:
                continue
            body_id = int(entry["body_id"])
            geom_ids = [
                geom_id
                for geom_id in range(int(model.ngeom))
                if int(model.geom_bodyid[geom_id]) == body_id
            ]
            visible_mask = np.isin(segmentation_geom, np.asarray(geom_ids, dtype=np.int32))
            visible_mask = np.asarray(visible_mask, dtype=bool)
            full_mask, border_truncated = self._project_full_silhouette(
                model,
                scratch,
                body_id,
                geom_ids,
                camera_pose,
                calibration,
                width,
                height,
            )
            visible_area = int(visible_mask.sum())
            full_area = int(full_mask.sum())
            if full_area > 0:
                visible_fraction = float(min(1.0, visible_area / float(full_area)))
            else:
                visible_fraction = 0.0
            if visible_area == 0:
                visibility_group = "FULLY_OCCLUDED" if full_area > 0 else "OUT_OF_VIEW"
            elif visible_fraction < 0.9:
                visibility_group = "PARTIALLY_OCCLUDED"
            else:
                visibility_group = "VISIBLE"
            counts = _encode_mask_rle(visible_mask)
            body_position = [float(v) for v in np.asarray(scratch.xpos[body_id], dtype=float)]
            body_orientation = [
                float(v) for v in quat_wxyz_to_xyzw(np.asarray(scratch.xquat[body_id], dtype=float))
            ]
            results.append(
                {
                    **entry,
                    "position_m": body_position,
                    "orientation_xyzw": body_orientation,
                    "mask_rle_counts": counts,
                    "mask_area_px": visible_area,
                    "visible_fraction": visible_fraction,
                    "visibility_group": visibility_group,
                    "border_truncated": bool(border_truncated),
                }
            )
        return {
            "success": True,
            "sim_time_s": (
                float(image_stamp_s)
                if image_stamp_s is not None
                else float(getattr(world, "sim_time_s", 0.0))
            ),
            "reset_generation": int(
                reset_generation if reset_generation is not None else world.reset_generation
            ),
            "width": width,
            "height": height,
            "frame_id": calibration.optical_frame_id,
            "matched_snapshot": bool(matched_snapshot),
            "objects": results,
            "message": (
                f"rendered {len(results)} instance masks at {width}x{height}; "
                f"matched_snapshot={matched_snapshot}"
            ),
        }

    def _project_full_silhouette(
        self,
        model: Any,
        data: Any,
        body_id: int,
        geom_ids: list[int],
        camera_pose: Any,
        calibration: Any,
        width: int,
        height: int,
    ) -> tuple[np.ndarray, bool]:
        import cv2
        import mujoco

        full_mask = np.zeros((height, width), dtype=bool)
        body_pos = np.asarray(data.xpos[body_id], dtype=float)
        body_rot = np.asarray(data.xmat[body_id], dtype=float).reshape(3, 3)
        border_truncated = False
        margin = 1.0
        for geom_id in geom_ids:
            geom_type = int(model.geom_type[geom_id])
            if geom_type == int(mujoco.mjtGeom.mjGEOM_PLANE):
                continue
            local_points = _geom_surface_points(geom_type, np.asarray(model.geom_size[geom_id]))
            if local_points.size == 0:
                continue
            geom_pos = np.asarray(model.geom_pos[geom_id], dtype=float)
            geom_rot = _quat_wxyz_to_matrix(np.asarray(model.geom_quat[geom_id], dtype=float))
            world_points = (
                body_pos[None, :, None]
                + body_rot[None, :, :]
                @ (geom_pos[None, :, None] + geom_rot[None, :, :] @ local_points[:, :, None])
            )[:, :, 0]
            projected: list[tuple[float, float]] = []
            for point in world_points:
                point_optical = camera_pose.rotation_world_from_optical.T @ (
                    point - camera_pose.position_world
                )
                if point_optical[2] <= 1e-6:
                    continue
                u = calibration.fx * point_optical[0] / point_optical[2] + calibration.cx
                v = calibration.fy * point_optical[1] / point_optical[2] + calibration.cy
                if not (math.isfinite(u) and math.isfinite(v)):
                    continue
                if u < -margin or u > width - 1 + margin or v < -margin or v > height - 1 + margin:
                    border_truncated = True
                projected.append((float(u), float(v)))
            if len(projected) < 2:
                continue
            pts = np.asarray(projected, dtype=np.float32)
            if len(pts) >= 3:
                hull = cv2.convexHull(pts.reshape(-1, 1, 2))
                poly = np.round(hull.reshape(-1, 2)).astype(np.int32)
                geom_mask = np.zeros((height, width), dtype=np.uint8)
                cv2.fillConvexPoly(geom_mask, poly, 1)
                full_mask |= geom_mask.astype(bool)
            else:
                x, y = int(round(pts[0, 0])), int(round(pts[0, 1]))
                if 0 <= x < width and 0 <= y < height:
                    full_mask[y, x] = True
        if full_mask.any():
            if (
                full_mask[0, :].any()
                or full_mask[-1, :].any()
                or full_mask[:, 0].any()
                or full_mask[:, -1].any()
            ):
                border_truncated = True
        return full_mask, border_truncated
