#!/usr/bin/env python3
"""Smoke Test 6: headless Open3D metric RGB-D back-projection, filtering, and plane segmentation."""

from __future__ import annotations

import json
import sys
import time
import traceback
from importlib import metadata
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np  # noqa: E402
import open3d as o3d  # noqa: E402
import scene_fixture  # noqa: E402

from smoke_common import peak_rss_mib, write_result  # noqa: E402

OUT_DIR = REPO_ROOT / "artifacts/task_1/open3d"
COMMAND = "source scripts/env.sh && python3 scripts/smoke/smoke_06_open3d_rgbd.py"


def reconstruct_mask(
    mask: np.ndarray,
    depth: np.ndarray,
    u_grid: np.ndarray,
    v_grid: np.ndarray,
    cam: dict,
) -> np.ndarray:
    """Back-project masked pixels into world coordinates using verified pinhole intrinsics."""
    depth_vals = depth[mask].astype(np.float64)
    u_vals = u_grid[mask].astype(np.float64)
    v_vals = v_grid[mask].astype(np.float64)
    x_opt = (u_vals - cam["cx"]) * depth_vals / cam["fx"]
    y_opt = (v_vals - cam["cy"]) * depth_vals / cam["fy"]
    z_opt = depth_vals
    rotation_mujoco = np.asarray(cam["rotation_world_from_mujoco_camera"], dtype=float)
    # Optical frame (x right, y down, z forward) from MuJoCo camera frame (x right, y up, z backward).
    rotation_optical = np.column_stack(
        [rotation_mujoco[:, 0], -rotation_mujoco[:, 1], -rotation_mujoco[:, 2]]
    )
    position = np.asarray(cam["position_world"], dtype=float)
    return position + np.column_stack([x_opt, y_opt, z_opt]) @ rotation_optical.T


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    result = {
        "smoke_test": "smoke_06_open3d_rgbd",
        "dependency": "Open3D CPU (open3d-cpu) RGB-D back-projection and geometry",
        "dependency_version": f"open3d {metadata.version('open3d-cpu')} (open3d-cpu 0.20.0)",
        "command": COMMAND,
        "device_backend": "CPU (headless, no GUI)",
        "expected_behavior": (
            "Back-project rendered metric RGB-D using verified camera intrinsics, filter invalid and "
            "out-of-range depths, remove outliers, and segment the known tabletop plane at z=0.26 m."
        ),
        "observed_behavior": "",
        "runtime_sec": None,
        "memory": {},
        "status": "FAIL",
        "errors": [],
        "evidence": ["artifacts/task_1/open3d/result.json"],
        "measurements": {},
    }
    try:
        model, data, _ = scene_fixture.load_scene(OUT_DIR)
        cam = scene_fixture.camera_info(model, data)
        t_render = time.perf_counter()
        render_out = scene_fixture.render_arrays(model, data)
        render_sec = time.perf_counter() - t_render
        rgb = render_out["rgb"]
        depth = render_out["depth"]
        height, width = depth.shape
        finite_depth = np.isfinite(depth)
        positive_depth = finite_depth & (depth > 0.0)
        # Workspace crop: keep metric depths in [0.1, 2.0] m for the tabletop fixture.
        crop = positive_depth & (depth >= 0.1) & (depth <= 2.0)

        t0 = time.perf_counter()
        u_grid, v_grid = np.meshgrid(np.arange(width), np.arange(height))
        points_world = reconstruct_mask(crop, depth, u_grid, v_grid, cam)
        if points_world.ndim != 2 or points_world.shape[1] != 3:
            raise AssertionError(f"unexpected point array shape: {points_world.shape}")
        if not np.isfinite(points_world).all():
            raise AssertionError("reconstruction produced non-finite coordinates")
        z_values = depth[crop]
        if not np.all(z_values > 0.0):
            raise AssertionError("non-positive depth survived invalid-depth filtering")

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points_world)
        pcd_filtered, inlier_indices = pcd.remove_statistical_outlier(
            nb_neighbors=20, std_ratio=2.0
        )
        outlier_removed = len(points_world) - len(inlier_indices)

        plane_model, plane_inliers = pcd_filtered.segment_plane(
            distance_threshold=0.005, ransac_n=3, num_iterations=1000
        )
        plane_model = [float(v) for v in plane_model]
        plane_points = np.asarray(pcd_filtered.points)[plane_inliers]
        plane_normal = np.asarray(plane_model[:3], dtype=float)
        plane_normal_norm = float(np.linalg.norm(plane_normal))
        unit_normal_z = float(abs(plane_model[2]) / plane_normal_norm)
        table_point = np.array([0.45, 0.0, scene_fixture.TABLE_TOP_Z])
        plane_distance_to_known_table = float(
            abs(np.dot(plane_model[:3], table_point) + plane_model[3]) / plane_normal_norm
        )
        table_bbox_mask = (
            (plane_points[:, 0] >= 0.10)
            & (plane_points[:, 0] <= 0.80)
            & (plane_points[:, 1] >= -0.45)
            & (plane_points[:, 1] <= 0.45)
        )
        table_plane_inliers_in_bbox = int(table_bbox_mask.sum())
        reconstruction_sec = time.perf_counter() - t0

        assert unit_normal_z >= 0.98, f"segmented plane normal is not tabletop-like: {plane_model}"
        assert plane_distance_to_known_table <= 0.005, (
            f"segmented plane is {plane_distance_to_known_table:.4f} m from known tabletop z="
            f"{scene_fixture.TABLE_TOP_Z}"
        )
        assert table_plane_inliers_in_bbox > 1000, (
            "too few tabletop plane inliers inside table region"
        )

        # Independent metric/geometry check using known red cube fixture geometry.
        r, g, b = rgb[..., 0].astype(int), rgb[..., 1].astype(int), rgb[..., 2].astype(int)
        red_mask = (r > 150) & (g < 80) & (b < 80)
        assert int(red_mask.sum()) > 200, "red cube was not visible in rendered RGB"
        red_points = reconstruct_mask(red_mask, depth, u_grid, v_grid, cam)
        spec = scene_fixture.FIXTURE_OBJECTS["red_cube"]
        center = np.asarray(spec["center"], dtype=float)
        half = np.asarray(spec["half_size"], dtype=float)
        inside_expanded = np.all(
            (red_points >= center - half - 0.02) & (red_points <= center + half + 0.02), axis=1
        )
        red_inside_fraction = float(inside_expanded.mean())
        red_p02 = np.percentile(red_points, 2, axis=0)
        red_p98 = np.percentile(red_points, 98, axis=0)
        assert red_inside_fraction >= 0.98, (
            f"only {red_inside_fraction:.3f} of red cube points lie within known box (+2 cm)"
        )

        # Save a small genuine point-cloud evidence artifact (ignored by git).
        pcd_small = pcd.voxel_down_sample(0.01)
        ply_path = OUT_DIR / "reconstructed_tabletop.ply"
        write_ok = bool(o3d.io.write_point_cloud(str(ply_path), pcd_small))
        assert write_ok and ply_path.is_file(), "failed to write point-cloud evidence artifact"
        ply_size_bytes = ply_path.stat().st_size

        metadata_out = {
            "dependency_package_selected": "open3d-cpu==0.20.0",
            "open3d_version": metadata.version("open3d-cpu"),
            "camera": cam,
            "backprojection_convention": (
                "MuJoCo camera looks along local -Z; depth is metric along viewing axis; "
                "optical frame uses x right, y down, z forward."
            ),
            "image_size": [width, height],
            "depth_total_pixels": int(depth.size),
            "depth_finite_pixels": int(finite_depth.sum()),
            "depth_positive_pixels": int(positive_depth.sum()),
            "depth_workspace_crop_pixels": int(crop.sum()),
            "depth_filtered_out_pixels": int(depth.size - int(crop.sum())),
            "depth_range_after_crop_m": [float(z_values.min()), float(z_values.max())],
            "reconstructed_points": int(points_world.shape[0]),
            "points_after_statistical_outlier_removal": int(len(inlier_indices)),
            "outlier_removed_points": int(outlier_removed),
            "point_cloud_world_min": points_world.min(axis=0).tolist(),
            "point_cloud_world_max": points_world.max(axis=0).tolist(),
            "voxel_downsample_size_m": 0.01,
            "saved_point_count": int(len(pcd_small.points)),
            "saved_ply_size_bytes": ply_size_bytes,
            "plane_model_ax_by_cz_plus_d": plane_model,
            "plane_normal_abs_z": unit_normal_z,
            "plane_inlier_count": int(len(plane_inliers)),
            "plane_inliers_in_known_table_region": table_plane_inliers_in_bbox,
            "plane_inliers_z_mean_m": float(plane_points[:, 2].mean()),
            "plane_inliers_z_std_m": float(plane_points[:, 2].std()),
            "known_table_top_z_m": scene_fixture.TABLE_TOP_Z,
            "plane_distance_to_known_table_plane_m": plane_distance_to_known_table,
            "red_cube_points": int(red_points.shape[0]),
            "red_cube_inside_known_box_plus_2cm_fraction": red_inside_fraction,
            "red_cube_point_percentile_2_world": red_p02.tolist(),
            "red_cube_point_percentile_98_world": red_p98.tolist(),
            "known_red_cube_center_world": center.tolist(),
            "known_red_cube_half_size_m": half.tolist(),
            "reconstruction_runtime_sec": round(reconstruction_sec, 6),
            "render_runtime_sec": round(render_sec, 6),
        }
        (OUT_DIR / "reconstruction_metadata.json").write_text(
            json.dumps(metadata_out, indent=2) + "\n", encoding="utf-8"
        )
        result["evidence"].extend(
            [
                "artifacts/task_1/open3d/reconstruction_metadata.json",
                "artifacts/task_1/open3d/reconstructed_tabletop.ply",
            ]
        )
        result["measurements"] = {
            "reconstructed_points": int(points_world.shape[0]),
            "points_after_outlier_removal": int(len(inlier_indices)),
            "plane_inliers": int(len(plane_inliers)),
            "plane_distance_to_known_table_plane_m": plane_distance_to_known_table,
            "plane_inliers_z_mean_m": metadata_out["plane_inliers_z_mean_m"],
            "plane_inliers_z_std_m": metadata_out["plane_inliers_z_std_m"],
            "red_cube_inside_known_box_plus_2cm_fraction": red_inside_fraction,
            "reconstruction_runtime_sec": round(reconstruction_sec, 6),
        }
        result["memory"] = {"peak_rss_mib": peak_rss_mib()}
        result["status"] = "PASS"
        result["observed_behavior"] = (
            f"Back-projected {points_world.shape[0]} valid workspace pixels to metric 3D points, removed "
            f"{outlier_removed} statistical outliers, and segmented the tabletop plane at z="
            f"{metadata_out['plane_inliers_z_mean_m']:.4f} m (distance to known z=0.26 m plane: "
            f"{plane_distance_to_known_table * 1000:.2f} mm). Red cube points align with known fixture "
            f"geometry ({red_inside_fraction * 100:.2f}% inside +2 cm box)."
        )
    except FileNotFoundError as exc:
        result["status"] = "BLOCKED"
        result["errors"].append(str(exc))
        result["observed_behavior"] = f"BLOCKED: {exc}"
    except Exception as exc:  # noqa: BLE001
        result["status"] = "FAIL"
        result["errors"].append(f"{type(exc).__name__}: {exc}")
        result["errors"].append(traceback.format_exc()[-2000:])
        result["observed_behavior"] = f"FAIL: {type(exc).__name__}: {exc}"
    finally:
        result["runtime_sec"] = round(time.perf_counter() - start, 3)
        result["memory"].setdefault("peak_rss_mib", peak_rss_mib())
        write_result(OUT_DIR / "result.json", result)
        print(
            json.dumps(
                {
                    "smoke_test": result["smoke_test"],
                    "status": result["status"],
                    "runtime_sec": result["runtime_sec"],
                }
            )
        )
    return 0 if result["status"] == "PASS" else (2 if result["status"] == "BLOCKED" else 1)


if __name__ == "__main__":
    raise SystemExit(main())
