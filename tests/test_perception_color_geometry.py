"""Unit tests for image validation, bbox conventions, and classical color classification."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from embodied_perception.color_classifier import ColorClassifier
from embodied_perception.configuration import load_perception_config
from embodied_perception.image_utils import validate_rgb_uint8
from embodied_perception.types import PerceptionError, validate_bbox_xyxy

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_perception_config(ROOT / "config")

pytestmark = pytest.mark.unit


def _solid_patch(rgb: tuple[int, int, int], height: int = 32, width: int = 32) -> np.ndarray:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, :] = np.asarray(rgb, dtype=np.uint8)
    return image


def test_image_validation_enforces_rgb_uint8_and_shape():
    good = np.zeros((24, 32, 3), dtype=np.uint8)
    validated = validate_rgb_uint8(good)
    assert validated.shape == (24, 32, 3)
    assert validated.dtype == np.uint8
    for bad in [
        np.zeros((24, 32), dtype=np.uint8),
        np.zeros((24, 32, 4), dtype=np.uint8),
        np.zeros((24, 32, 3), dtype=np.float32),
        np.zeros((24, 32, 3), dtype=np.uint8).tolist(),
        np.zeros((4, 4, 3), dtype=np.uint8),
    ]:
        with pytest.raises(PerceptionError) as exc:
            validate_rgb_uint8(bad)  # type: ignore[arg-type]
        assert exc.value.code == "INVALID_IMAGE"


def test_channel_order_is_preserved_red_vs_blue():
    red = _solid_patch((220, 20, 20))
    blue = _solid_patch((20, 20, 220))
    classifier = ColorClassifier(CONFIG)
    mask = np.ones((32, 32), dtype=bool)
    red_result = classifier.classify(red, mask)
    blue_result = classifier.classify(blue, mask)
    assert red_result.label == "red" and not red_result.unknown
    assert blue_result.label == "blue" and not blue_result.unknown
    assert red_result.label != blue_result.label


@pytest.mark.parametrize(
    ("rgb", "expected"),
    [
        ((214, 38, 38), "red"),
        ((42, 170, 60), "green"),
        ((42, 76, 216), "blue"),
        ((226, 205, 42), "yellow"),
        ((238, 126, 24), "orange"),
        ((130, 64, 178), "purple"),
        ((42, 178, 190), "cyan"),
        ((226, 120, 165), "pink"),
        ((125, 78, 42), "brown"),
        ((232, 232, 232), "white"),
        ((30, 30, 30), "black"),
        ((150, 150, 155), "gray"),
    ],
)
def test_palette_synthetic_patches(rgb, expected):
    classifier = ColorClassifier(CONFIG)
    image = _solid_patch(rgb)
    mask = np.ones((32, 32), dtype=bool)
    result = classifier.classify(image, mask)
    assert result.label == expected, (rgb, result.label, result.stats)
    assert not result.unknown
    assert 0.0 <= result.confidence <= 1.0
    assert result.stats["median_rgb"]


def test_brightness_variation_and_specular_highlight_rejection():
    classifier = ColorClassifier(CONFIG)
    mask = np.ones((32, 32), dtype=bool)
    base = np.asarray((42, 76, 216), dtype=np.uint8)
    dark = np.clip(base.astype(float) * 0.75, 0, 255).astype(np.uint8)
    dark_image = np.zeros((32, 32, 3), dtype=np.uint8)
    dark_image[:, :] = dark
    assert classifier.classify(dark_image, mask).label == "blue"
    highlight = dark_image.copy()
    highlight[12:20, 8:24] = (255, 255, 255)
    result = classifier.classify(highlight, mask)
    assert result.label == "blue"
    assert result.stats["specular_excluded_pixels"] > 0


def test_background_contamination_and_mixed_masks():
    classifier = ColorClassifier(CONFIG)
    image = _solid_patch((214, 38, 38), height=40, width=40)
    image[:, 32:] = (230, 230, 230)
    mask = np.ones((40, 40), dtype=bool)
    result = classifier.classify(image, mask)
    assert result.label == "red"

    mixed = np.zeros((40, 40, 3), dtype=np.uint8)
    mixed[:, :20] = (214, 38, 38)
    mixed[:, 20:] = (42, 76, 216)
    mixed_result = classifier.classify(mixed, np.ones((40, 40), dtype=bool))
    assert mixed_result.unknown is True
    assert mixed_result.ambiguous is True
    assert mixed_result.label == "unknown"

    tiny_mask = np.zeros((40, 40), dtype=bool)
    tiny_mask[0, 0] = True
    tiny_result = classifier.classify(mixed, tiny_mask)
    assert tiny_result.unknown is True
    assert tiny_result.label == "unknown"


def test_bbox_validation_clipping_and_rejection():
    bbox, border, clipped = validate_bbox_xyxy([10.0, 20.0, 100.0, 120.0], 640, 480)
    assert bbox == (10.0, 20.0, 100.0, 120.0)
    assert border is False and clipped is False

    bbox, border, clipped = validate_bbox_xyxy([-5.0, 10.0, 50.0, 60.0], 640, 480)
    assert bbox == (0.0, 10.0, 50.0, 60.0)
    assert border is True and clipped is True

    bbox, border, clipped = validate_bbox_xyxy([0.0, 0.0, 639.5, 479.5], 640, 480)
    assert bbox[2] <= 640.0 and bbox[3] <= 480.0
    assert border is True

    for bad in [
        [1.0, 2.0, 1.0, 4.0],
        [1.0, 5.0, 4.0, 2.0],
        [float("nan"), 0.0, 10.0, 10.0],
        [float("inf"), 0.0, 10.0, 10.0],
        [1.0, 0.0, 1.5, 4.0],
        [0.0, 0.0, 1.0],
    ]:
        with pytest.raises(ValueError):
            validate_bbox_xyxy(bad, 640, 480)
    with pytest.raises(ValueError):
        validate_bbox_xyxy([700.0, 10.0, 800.0, 100.0], 640, 480)
    with pytest.raises(ValueError):
        validate_bbox_xyxy([0.0, 0.0, 10.0, 10.0], 640, 480, min_side_px=20.0)
