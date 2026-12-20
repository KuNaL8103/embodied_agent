"""Unit tests for perception-derived scene manipulation eligibility."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from embodied_scene.configuration import load_scene_config
from embodied_scene.eligibility import ManipulationReason, assess_manipulation_eligibility
from embodied_scene.objects import ObjectGeometry

ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.unit


def _geometry(shape: str = "box", **updates):
    if shape == "box":
        base = {
            "valid": True,
            "shape": "box",
            "footprint_length_m": 0.05,
            "footprint_width_m": 0.05,
            "height_m": 0.05,
            "footprint_yaw_rad": 0.0,
            "yaw_observable": True,
            "yaw_period_rad": 1.5708,
            "geometry_quality": 0.9,
            "dimension_uncertainty_m": (0.002, 0.002, 0.002),
            "partial_observation": False,
            "occlusion_boundary_fraction": 0.0,
            "measured_lowest_height_m": 0.0,
            "fit_residual_m": 0.0005,
            "point_count": 120,
            "flags": [],
            "measured_quantities": {},
        }
    elif shape in ("cylinder", "cup"):
        base = {
            "valid": True,
            "shape": shape,
            "footprint_length_m": 0.05,
            "footprint_width_m": 0.05,
            "height_m": 0.08,
            "footprint_yaw_rad": 0.0,
            "yaw_observable": False,
            "yaw_period_rad": 0.0,
            "geometry_quality": 0.9,
            "dimension_uncertainty_m": (0.002, 0.002, 0.002),
            "partial_observation": False,
            "occlusion_boundary_fraction": 0.0,
            "measured_lowest_height_m": 0.0,
            "fit_residual_m": 0.0005,
            "point_count": 120,
            "flags": [],
            "measured_quantities": {"circle_fit_rms_m": 0.001},
        }
    else:
        base = {
            "valid": True,
            "shape": shape,
            "footprint_length_m": 0.05,
            "footprint_width_m": 0.05,
            "height_m": 0.05,
            "point_count": 120,
        }
    base.update(updates)
    return ObjectGeometry(**base)


def _node(label: str = "cube", **updates):
    payload = {
        "node_kind": "semantic_object",
        "label": label,
        "aliases": [label],
        "visibility_state": "VISIBLE",
        "tracking_state": "CONFIRMED",
        "support_surface": "table",
        "partial_observation": False,
        "shape": "box",
    }
    payload.update(updates)
    return SimpleNamespace(**payload)


@pytest.fixture(scope="module")
def config():
    return load_scene_config(ROOT / "config")


def test_valid_geometries_are_eligible(config):
    ok, reasons = assess_manipulation_eligibility(
        _node(), _geometry(), config, point_cloud_summary={"valid_depth_fraction": 1.0}
    )
    assert ok and reasons == []
    ok_cyl, reasons_cyl = assess_manipulation_eligibility(
        _node(label="cylinder", shape="cylinder"),
        _geometry("cylinder"),
        config,
        point_cloud_summary={"valid_depth_fraction": 1.0},
    )
    assert ok_cyl and reasons_cyl == []
    ok_cup, reasons_cup = assess_manipulation_eligibility(
        _node(label="cup", shape="cup"),
        _geometry("cup"),
        config,
        point_cloud_summary={"valid_depth_fraction": 1.0},
    )
    assert ok_cup and reasons_cup == []


def test_invalid_partial_occluded_and_uncertain_geometries_rejected(config):
    summary = {"valid_depth_fraction": 1.0}
    ok, reasons = assess_manipulation_eligibility(
        _node(), _geometry(valid=False), config, point_cloud_summary=summary
    )
    assert not ok and ManipulationReason.INVALID_GEOMETRY in reasons
    ok, reasons = assess_manipulation_eligibility(
        _node(partial_observation=True), _geometry(), config, point_cloud_summary=summary
    )
    assert not ok and ManipulationReason.PARTIAL_OBSERVATION in reasons
    ok, reasons = assess_manipulation_eligibility(
        _node(),
        _geometry(occlusion_boundary_fraction=0.5),
        config,
        point_cloud_summary=summary,
    )
    assert not ok and ManipulationReason.OCCLUDED_BOUNDARY in reasons
    ok, reasons = assess_manipulation_eligibility(
        _node(support_surface="unknown"), _geometry(), config, point_cloud_summary=summary
    )
    assert not ok and ManipulationReason.SUPPORT_UNKNOWN in reasons
    ok, reasons = assess_manipulation_eligibility(
        _node(),
        _geometry(geometry_quality=0.2, dimension_uncertainty_m=(0.1, 0.1, 0.1)),
        config,
        point_cloud_summary=summary,
    )
    assert not ok
    assert ManipulationReason.LOW_GEOMETRY_QUALITY in reasons
    assert ManipulationReason.EXCESSIVE_UNCERTAINTY in reasons


def test_point_cloud_support_and_shape_consistency_rejected(config):
    ok, reasons = assess_manipulation_eligibility(
        _node(),
        _geometry(point_count=40),
        config,
        point_count=40,
        point_cloud_summary={"valid_depth_fraction": 0.3, "outlier_fraction": 0.8},
    )
    assert not ok
    assert ManipulationReason.INSUFFICIENT_POINT_SUPPORT in reasons
    assert ManipulationReason.INSUFFICIENT_DEPTH_SUPPORT in reasons
    assert ManipulationReason.EXCESSIVE_OUTLIERS in reasons
    ok, reasons = assess_manipulation_eligibility(
        _node(),
        _geometry(flags=["combined_point_cloud_geometry"]),
        config,
        point_cloud_summary={
            "valid_depth_fraction": 1.0,
            "cluster_count": 2,
            "cluster_concentration": 0.4,
        },
    )
    assert not ok
    assert ManipulationReason.INCONSISTENT_SHAPE_FIT in reasons
    assert ManipulationReason.MULTIPLE_POINT_CLUSTERS in reasons
    ok, reasons = assess_manipulation_eligibility(
        _node(label="cube"),
        _geometry(footprint_length_m=0.1, footprint_width_m=0.04),
        config,
        point_cloud_summary={"valid_depth_fraction": 1.0},
    )
    assert not ok
    assert ManipulationReason.FOOTPRINT_SHAPE_MISMATCH in reasons
    ok, reasons = assess_manipulation_eligibility(
        _node(label="cube"),
        _geometry(measured_lowest_height_m=0.04),
        config,
        point_cloud_summary={"valid_depth_fraction": 1.0},
    )
    assert not ok and ManipulationReason.BASE_NOT_OBSERVED in reasons
    ok, reasons = assess_manipulation_eligibility(
        _node(label="cylinder"),
        _geometry(),
        config,
        point_cloud_summary={"valid_depth_fraction": 1.0},
    )
    assert not ok and ManipulationReason.SEMANTIC_GEOMETRY_MISMATCH in reasons
    ok, reasons = assess_manipulation_eligibility(
        _node(),
        _geometry("irregular"),
        config,
        point_cloud_summary={"valid_depth_fraction": 1.0},
    )
    assert not ok
    assert ManipulationReason.UNSUPPORTED_SHAPE in reasons
    ok, reasons = assess_manipulation_eligibility(
        _node(node_kind="visual_region"),
        _geometry(),
        config,
        point_cloud_summary={"valid_depth_fraction": 1.0},
    )
    assert not ok and ManipulationReason.NON_SEMANTIC_NODE in reasons
