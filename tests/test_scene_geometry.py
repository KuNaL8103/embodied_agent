"""Unit tests for calibrated RGB-D geometry, point-cloud extraction, support and object fits."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

from scene_test_utils import (  # noqa: E402
    CAMERA_POSITION,
    CAMERA_ROTATION,
    SCENE_CX,
    SCENE_CY,
    SCENE_FX,
    SCENE_FY,
    SCENE_HEIGHT,
    SCENE_WIDTH,
    TABLE_TOP_Z,
    box_object,
    camera_info_dict,
    cylinder_object,
    render_tabletop_depth,
    scene_config,
)

from embodied_scene.geometry import (  # noqa: E402
    CameraModel,
    GeometryError,
    RigidTransform,
    backproject_depth_world,
    extract_instance_point_cloud,
    fit_sphere,
    minimum_area_rectangle_2d,
    point_in_oriented_footprint,
)
from embodied_scene.objects import estimate_object_geometry  # noqa: E402
from embodied_scene.support import estimate_table_plane  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.mock]


@pytest.fixture(scope="module")
def config():
    return scene_config()


@pytest.fixture(scope="module")
def camera():
    return CameraModel.from_camera_info(
        camera_info_dict(),
        expected_width=SCENE_WIDTH,
        expected_height=SCENE_HEIGHT,
        expected_frame_id="camera_color_optical_frame",
    )


@pytest.fixture(scope="module")
def world_optical_transform():
    return RigidTransform(
        tuple(float(v) for v in CAMERA_POSITION),
        CAMERA_ROTATION,
        source_frame="camera_color_optical_frame",
        target_frame="world",
    )


def test_backprojection_exact_pinhole_and_rigid_transform(camera, world_optical_transform):
    u, v, z = 400.0, 250.0, 1.25
    point_optical = camera.backproject_pixels(np.array([u]), np.array([v]), np.array([z]))[0]
    assert point_optical[0] == pytest.approx((u - SCENE_CX) * z / SCENE_FX, abs=1e-12)
    assert point_optical[1] == pytest.approx((v - SCENE_CY) * z / SCENE_FY, abs=1e-12)
    assert point_optical[2] == pytest.approx(z, abs=1e-12)
    point_world = world_optical_transform.apply(point_optical[None, :])[0]
    depth = np.zeros((SCENE_HEIGHT, SCENE_WIDTH), dtype=np.float32)
    depth[int(v), int(u)] = float(z)
    points, valid = backproject_depth_world(depth, camera, world_optical_transform)
    assert valid.sum() == 1
    assert np.allclose(points[int(v), int(u)], point_world, atol=1e-9)
    # Round-trip projection returns the original pixel.
    projected = camera.project_optical(point_optical[None, :])[0]
    assert projected[0] == pytest.approx(u, abs=1e-9)
    assert projected[1] == pytest.approx(v, abs=1e-9)


def test_backprojection_rejects_nonfinite_negative_and_mismatched_frames(
    camera, world_optical_transform
):
    depth = np.full((SCENE_HEIGHT, SCENE_WIDTH), np.nan, dtype=np.float32)
    depth[10, 10] = -1.0
    depth[11, 10] = 0.0
    depth[12, 10] = 2.0
    points, valid = backproject_depth_world(depth, camera, world_optical_transform)
    assert valid.sum() == 1
    assert np.all(points[~valid] == 0.0)
    bad_calibration = camera_info_dict()
    bad_calibration["d"] = [0.1, 0.0, 0.0, 0.0, 0.0]
    with pytest.raises(GeometryError, match="UNSUPPORTED_DISTORTION"):
        CameraModel.from_camera_info(
            bad_calibration,
            expected_width=SCENE_WIDTH,
            expected_height=SCENE_HEIGHT,
            expected_frame_id="camera_color_optical_frame",
        )
    wrong_size = camera_info_dict()
    wrong_size["width"] = 320
    with pytest.raises(GeometryError, match="CALIBRATION_DIMENSION_MISMATCH"):
        CameraModel.from_camera_info(
            wrong_size,
            expected_width=SCENE_WIDTH,
            expected_height=SCENE_HEIGHT,
            expected_frame_id="camera_color_optical_frame",
        )
    wrong_frame = RigidTransform(
        tuple(float(v) for v in CAMERA_POSITION),
        CAMERA_ROTATION,
        source_frame="other_optical_frame",
        target_frame="world",
    )
    with pytest.raises(GeometryError, match="FRAME_MISMATCH"):
        backproject_depth_world(
            np.ones((SCENE_HEIGHT, SCENE_WIDTH), dtype=np.float32), camera, wrong_frame
        )
    bad_rotation = np.eye(3)
    bad_rotation[0, 0] = 2.0
    with pytest.raises(GeometryError, match="INVALID_TRANSFORM"):
        RigidTransform((0.0, 0.0, 0.0), bad_rotation, "a", "b")


def test_instance_cloud_extraction_filters_invalid_depth_flying_pixels_and_outliers(
    config, camera, world_optical_transform
):
    depth, masks = render_tabletop_depth(
        [box_object("box", (0.50, 0.0, TABLE_TOP_Z + 0.025), (0.05, 0.05, 0.05))]
    )
    mask = masks["box"].copy()
    cloud = extract_instance_point_cloud(
        depth,
        mask,
        camera,
        world_optical_transform,
        point_config=config.point_cloud,
        depth_min_m=config.rgbd.min_depth_m,
        depth_max_m=config.rgbd.max_depth_m,
    )
    assert cloud.valid is True
    assert cloud.points_before_filter > 100
    assert cloud.outlier_fraction >= 0.0
    assert cloud.valid_depth_fraction > 0.9
    bounds_center = 0.5 * (cloud.points_world.min(axis=0) + cloud.points_world.max(axis=0))
    assert abs(bounds_center[0] - 0.50) < 0.006 and abs(bounds_center[1]) < 0.006
    # Inject invalid depth, a flying-depth pixel, and an isolated far outlier.
    corrupted = depth.copy()
    ys, xs = np.where(mask)
    cy, cx = int(ys[len(ys) // 2]), int(xs[len(xs) // 2])
    corrupted[cy, cx] = 0.0
    edge_y, edge_x = int(ys[0]), int(xs[0])
    corrupted[edge_y, edge_x] = 4.5
    corrupted_depth, _ = render_tabletop_depth(
        [box_object("box", (0.50, 0.0, TABLE_TOP_Z + 0.025), (0.05, 0.05, 0.05))]
    )
    corrupted_depth[cy, cx] = 0.0
    corrupted_depth[edge_y, edge_x] = np.inf
    corrupted_cloud = extract_instance_point_cloud(
        corrupted_depth,
        mask,
        camera,
        world_optical_transform,
        point_config=config.point_cloud,
        depth_min_m=config.rgbd.min_depth_m,
        depth_max_m=config.rgbd.max_depth_m,
    )
    assert corrupted_cloud.valid is True
    assert corrupted_cloud.valid_depth_pixels <= cloud.valid_depth_pixels
    # Empty, malformed and all-invalid masks are rejected explicitly.
    empty = extract_instance_point_cloud(
        depth,
        np.zeros_like(mask),
        camera,
        world_optical_transform,
        point_config=config.point_cloud,
    )
    assert empty.valid is False and "EMPTY_MASK" in empty.rejection_reasons
    with pytest.raises(GeometryError, match="MASK_DIMENSION_MISMATCH"):
        extract_instance_point_cloud(
            depth,
            np.ones((2, 2), dtype=bool),
            camera,
            world_optical_transform,
            point_config=config.point_cloud,
        )
    invalid = extract_instance_point_cloud(
        np.zeros_like(depth),
        mask,
        camera,
        world_optical_transform,
        point_config=config.point_cloud,
    )
    assert invalid.valid is False and "NO_VALID_DEPTH" in invalid.rejection_reasons


def test_table_plane_estimation_valid_and_failure_modes(config, camera, world_optical_transform):
    depth, _ = render_tabletop_depth(
        [box_object("box", (0.50, 0.0, TABLE_TOP_Z + 0.025), (0.05, 0.05, 0.05))]
    )
    plane = estimate_table_plane(depth, camera, world_optical_transform, config.table_plane)
    assert plane.valid is True
    assert plane.status == "VALID"
    assert plane.normal_world[2] == pytest.approx(1.0, abs=1e-3)
    assert plane.table_top_z_m == pytest.approx(TABLE_TOP_Z, abs=0.002)
    assert plane.inlier_count > 1000
    assert 0.0 < plane.confidence <= 1.0
    # Invalid depth fails explicitly.
    failed = estimate_table_plane(
        np.zeros_like(depth), camera, world_optical_transform, config.table_plane
    )
    assert failed.valid is False and failed.status == "NO_CANDIDATE_POINTS"
    # Shifted support plane conflicts with the configured static prior.
    shifted, _ = render_tabletop_depth([], table_top_z=0.35)
    conflict = estimate_table_plane(shifted, camera, world_optical_transform, config.table_plane)
    assert conflict.valid is False
    assert conflict.status == "STATIC_PRIOR_CONFLICT"
    assert conflict.prior_consistent is False


def test_known_cuboid_and_rotated_rectangular_block_geometry(
    config, camera, world_optical_transform
):
    yaw = 0.45
    objects = [
        box_object(
            "block",
            (0.52, -0.05, TABLE_TOP_Z + 0.02),
            (0.075, 0.040, 0.040),
            yaw_rad=yaw,
        ),
        box_object(
            "cube",
            (0.36, 0.18, TABLE_TOP_Z + 0.025),
            (0.05, 0.05, 0.05),
            yaw_rad=0.2,
        ),
    ]
    depth, masks = render_tabletop_depth(objects)
    plane = estimate_table_plane(depth, camera, world_optical_transform, config.table_plane)
    assert plane.valid
    for object_id, label, expected_center, expected_size in (
        ("block", "rectangular_block", (0.52, -0.05), (0.075, 0.040, 0.040)),
        ("cube", "cube", (0.36, 0.18), (0.05, 0.05, 0.05)),
    ):
        cloud = extract_instance_point_cloud(
            depth,
            masks[object_id],
            camera,
            world_optical_transform,
            point_config=config.point_cloud,
        )
        geometry = estimate_object_geometry(
            cloud,
            label=label,
            support_plane=plane,
            config=config,
            pixel_scale_m=cloud.mean_depth_m / camera.fx,
        )
        assert geometry.valid is True, geometry.rejection_reasons
        assert geometry.shape == "box"
        xy_error = math.hypot(
            geometry.center_xyz[0] - expected_center[0],
            geometry.center_xyz[1] - expected_center[1],
        )
        assert xy_error < 0.010
        assert geometry.height_m == pytest.approx(expected_size[2], abs=0.005)
        assert geometry.center_xyz[2] == pytest.approx(
            TABLE_TOP_Z + 0.5 * expected_size[2], abs=0.005
        )
        assert geometry.geometry_quality > 0.5
        assert geometry.partial_observation is False
        if label == "rectangular_block":
            assert geometry.yaw_observable is True
            assert geometry.yaw_period_rad == pytest.approx(math.pi)
            error = abs((geometry.yaw_rad - 0.45 + 0.5 * math.pi) % math.pi - 0.5 * math.pi)
            assert error < 0.15
            assert geometry.footprint_length_m == pytest.approx(0.075, abs=0.010)
            assert geometry.footprint_width_m == pytest.approx(0.040, abs=0.010)
        else:
            assert geometry.yaw_period_rad == pytest.approx(math.pi / 2.0)


def test_cylinder_geometry_and_rotational_symmetry_yaw_unobservable(
    config, camera, world_optical_transform
):
    depth, masks = render_tabletop_depth(
        [cylinder_object("cyl", (0.50, 0.05, TABLE_TOP_Z + 0.04), 0.025, 0.08)]
    )
    plane = estimate_table_plane(depth, camera, world_optical_transform, config.table_plane)
    cloud = extract_instance_point_cloud(
        depth,
        masks["cyl"],
        camera,
        world_optical_transform,
        point_config=config.point_cloud,
    )
    geometry = estimate_object_geometry(
        cloud,
        label="cylinder",
        support_plane=plane,
        config=config,
        pixel_scale_m=cloud.mean_depth_m / camera.fx,
    )
    assert geometry.valid is True, geometry.rejection_reasons
    assert geometry.shape == "cylinder"
    assert math.hypot(geometry.center_xyz[0] - 0.50, geometry.center_xyz[1] - 0.05) < 0.010
    assert geometry.footprint_length_m == pytest.approx(0.050, abs=0.010)
    assert geometry.height_m == pytest.approx(0.080, abs=0.006)
    assert geometry.yaw_observable is False
    assert geometry.yaw_period_rad == 0.0
    assert geometry.yaw_rad == 0.0
    assert geometry.orientation_xyzw == (0.0, 0.0, 0.0, 1.0)


def test_sphere_fit_recovers_center_and_radius_from_visible_hemisphere():
    radius = 0.035
    center = np.array([0.45, -0.1, 0.295])
    # Visible upper hemisphere plus part of side, with small depth noise.
    rng = np.random.default_rng(7)
    theta = rng.uniform(0.0, 2.0 * math.pi, size=600)
    phi = rng.uniform(0.0, 0.9 * math.pi / 2.0, size=600)
    points = center + radius * np.stack(
        [np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)], axis=-1
    )
    fit = fit_sphere(points, max_rms_m=0.006)
    assert fit.valid is True
    assert np.linalg.norm(np.asarray(fit.center_xyz) - center) < 0.002
    assert fit.radius_m == pytest.approx(radius, abs=0.002)


def test_minimum_area_rectangle_deterministic_and_footprint_containment():
    yaw = 0.3
    c, s = math.cos(yaw), math.sin(yaw)
    local = np.array([[0.06, 0.02], [-0.06, 0.02], [-0.06, -0.02], [0.06, -0.02]])
    rotation = np.array([[c, -s], [s, c]])
    points = local @ rotation.T + np.array([0.4, 0.1])
    first = minimum_area_rectangle_2d(points)
    second = minimum_area_rectangle_2d(points)
    assert first == second
    assert first.length_m == pytest.approx(0.12, abs=1e-6)
    assert first.width_m == pytest.approx(0.04, abs=1e-6)
    assert first.yaw_rad == pytest.approx(yaw, abs=1e-6)
    assert point_in_oriented_footprint(
        (0.4, 0.1),
        center_xy=first.center_xy,
        yaw_rad=first.yaw_rad,
        length_m=first.length_m,
        width_m=first.width_m,
    )
    assert not point_in_oriented_footprint(
        (0.4, 0.2),
        center_xy=first.center_xy,
        yaw_rad=first.yaw_rad,
        length_m=first.length_m,
        width_m=first.width_m,
    )


def test_partial_observation_marks_uncertainty_and_flat_object_is_rejected(
    config, camera, world_optical_transform
):
    depth, masks = render_tabletop_depth(
        [box_object("box", (0.50, 0.0, TABLE_TOP_Z + 0.025), (0.05, 0.05, 0.05))]
    )
    plane = estimate_table_plane(depth, camera, world_optical_transform, config.table_plane)
    cloud = extract_instance_point_cloud(
        depth,
        masks["box"],
        camera,
        world_optical_transform,
        point_config=config.point_cloud,
    )
    full = estimate_object_geometry(cloud, label="cube", support_plane=plane, config=config)
    partial = estimate_object_geometry(
        cloud,
        label="cube",
        support_plane=plane,
        config=config,
        occlusion_boundary_fraction=0.5,
        border_truncated=True,
    )
    assert full.partial_observation is False
    assert partial.partial_observation is True
    assert partial.position_uncertainty_scalar_m > full.position_uncertainty_scalar_m
    assert partial.dimension_uncertainty_scalar_m > full.dimension_uncertainty_scalar_m
    assert partial.geometry_quality < full.geometry_quality
    # A flat table-marking mask labeled as a physical object is rejected by
    # geometry validation rather than reported as an object with false height.
    flat_depth, _ = render_tabletop_depth([])
    table_mask = flat_depth > 0.0
    flat_cloud = extract_instance_point_cloud(
        flat_depth,
        table_mask,
        camera,
        world_optical_transform,
        point_config=config.point_cloud,
    )
    flat_geometry = estimate_object_geometry(
        flat_cloud, label="block", support_plane=plane, config=config
    )
    assert flat_geometry.valid is False
    assert "FLAT_GEOMETRY" in flat_geometry.rejection_reasons
