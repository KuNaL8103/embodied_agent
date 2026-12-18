"""Unit tests for detection filtering, duplicate suppression, and ambiguity handling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from embodied_perception.configuration import load_perception_config
from embodied_perception.mask_codec import encode_mask
from embodied_perception.postprocessing import (
    box_iou,
    evaluate_query_ambiguity,
    filter_candidates,
    mask_iou,
    suppress_box_duplicates,
    suppress_mask_duplicates,
)
from embodied_perception.query_processor import QueryProcessor
from embodied_perception.types import (
    AmbiguityInfo,
    ColorEstimate,
    Detection2D,
    DetectionCandidate,
    MaskRLE,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_perception_config(ROOT / "config")

pytestmark = pytest.mark.unit


def candidate(
    cid: str,
    label: str,
    bbox: tuple[float, float, float, float],
    confidence: float = 0.8,
    *,
    query: str | None = None,
    query_index: int = 0,
) -> DetectionCandidate:
    return DetectionCandidate(
        candidate_id=cid,
        query_index=query_index,
        matched_query=query or label,
        formatted_query=query or label,
        model_text_label=query or label,
        label=label,
        confidence=confidence,
        bbox_xyxy=bbox,
        bbox_area_px=(bbox[2] - bbox[0]) * (bbox[3] - bbox[1]),
        query_batch_index=0,
    )


def detection(
    did: str,
    label: str,
    bbox: tuple[float, float, float, float],
    confidence: float,
    *,
    color: str = "red",
    unknown_color: bool = False,
    query: str = "q",
    query_index: int = 0,
    mask: MaskRLE | None = None,
) -> Detection2D:
    return Detection2D(
        detection_id=did,
        label=label,
        matched_query=query,
        model_text_label=query,
        confidence=confidence,
        bbox_xyxy=bbox,
        bbox_area_px=(bbox[2] - bbox[0]) * (bbox[3] - bbox[1]),
        mask=mask,
        mask_quality=0.9 if mask else None,
        mask_area_px=mask.foreground_pixels if mask else 0,
        mask_area_fraction=mask.area_fraction if mask else 0.0,
        color=ColorEstimate(
            label="unknown" if unknown_color else color,
            confidence=0.5 if unknown_color else 0.9,
            unknown=unknown_color,
            ambiguous=unknown_color,
        ),
        source="grounding_dino",
        source_observation_id="obs-1",
        query_index=query_index,
    )


def test_box_and_mask_iou():
    assert box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert box_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert box_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)
    mask_a = np.zeros((10, 10), dtype=bool)
    mask_b = np.zeros((10, 10), dtype=bool)
    mask_a[:5, :] = True
    mask_b[:5, :5] = True
    assert mask_iou(mask_a, mask_b) == pytest.approx(0.5)
    mask_b[:] = False
    mask_b[6:, :] = True
    assert mask_iou(mask_a, mask_b) == 0.0


def test_filter_candidates_thresholds_area_oversized_and_aspect():
    cands = [
        candidate("c1", "cube", (10, 10, 30, 30), 0.30),
        candidate("c2", "cube", (10, 10, 30, 30), 0.20),
        candidate("c3", "cube", (10, 10, 12, 12), 0.9),
        candidate("c4", "tray", (0, 0, 500, 500), 0.9),
        candidate("c5", "cylinder", (10, 10, 50, 40), 0.9),  # wide aspect -> filtered
        candidate("c6", "cylinder", (10, 10, 30, 50), 0.9),
    ]
    result = filter_candidates(cands, CONFIG, image_area_px=640 * 480)
    kept_ids = {c.candidate_id for c in result.kept}
    assert kept_ids == {"c1", "c6"}
    assert result.rejected_counts["below_threshold"] == 1
    assert result.rejected_counts["small_area"] == 1
    assert result.rejected_counts["oversized_bbox"] == 1
    assert result.rejected_counts["category_aspect_filter"] == 1
    override = filter_candidates(
        cands, CONFIG, box_threshold_override=0.25, image_area_px=640 * 480
    )
    assert "c2" not in {c.candidate_id for c in override.kept}


def test_box_duplicate_suppression_same_category_and_generic_block():
    cands = [
        candidate("a", "cube", (10, 10, 50, 50), 0.8),
        candidate("b", "cube", (11, 10, 50, 50), 0.7),
        candidate("c", "block", (10, 10, 50, 50), 0.6),
        candidate("d", "cylinder", (10, 10, 50, 50), 0.9),
    ]
    result = suppress_box_duplicates(cands, CONFIG)
    kept = [c.candidate_id for c in result.kept]
    assert "a" in kept and "d" in kept
    assert "b" not in kept and "c" not in kept
    assert len(result.events) == 2


def test_distinct_categories_with_overlapping_boxes_are_not_suppressed():
    cands = [
        candidate("cube", "cube", (10, 10, 40, 40), 0.8),
        candidate("rect", "rectangular_block", (10, 10, 40, 40), 0.7),
        candidate("cyl", "cylinder", (10, 10, 40, 40), 0.9),
    ]
    result = suppress_box_duplicates(cands, CONFIG)
    assert {c.candidate_id for c in result.kept} == {"cube", "rect", "cyl"}
    assert result.events == []


def test_nested_container_and_contained_object_are_preserved():
    container = candidate("container", "container", (10, 10, 110, 90), 0.9)
    cube = candidate("cube", "cube", (40, 35, 70, 65), 0.7)
    # High box overlap in a synthetic nested fixture is still preserved because
    # the inner object is smaller and contained.
    nested = suppress_box_duplicates([container, cube], CONFIG)
    assert {c.candidate_id for c in nested.kept} == {"container", "cube"}
    assert nested.nested_preserved == 1
    mask_container = np.zeros((120, 120), dtype=bool)
    mask_container[10:90, 10:110] = True
    mask_cube = np.zeros((120, 120), dtype=bool)
    mask_cube[35:65, 40:70] = True
    nested_mask = suppress_mask_duplicates(
        [
            (container, encode_mask(mask_container)),
            (cube, encode_mask(mask_cube)),
        ],
        CONFIG,
    )
    assert {c.candidate_id for c, _m in nested_mask.kept} == {"container", "cube"}
    assert nested_mask.nested_preserved == 1


def test_container_and_same_box_label_conflict_is_not_treated_as_nested():
    container = candidate("container", "container", (10, 10, 110, 110), 0.9)
    cube = candidate("cube", "cube", (12, 12, 108, 108), 0.8)
    result = suppress_box_duplicates([container, cube], CONFIG)
    # Different categories are never suppressed by box NMS, but the nested
    # helper must not claim the near-identical box as a preserved nested pair.
    assert result.nested_preserved == 0


def test_mask_duplicate_suppression_and_degraded_mask_fallback():
    mask_a = np.zeros((60, 60), dtype=bool)
    mask_a[10:40, 10:40] = True
    mask_b = mask_a.copy()
    cands = [
        (candidate("a", "cube", (10, 10, 40, 40), 0.8), encode_mask(mask_a)),
        (candidate("b", "cube", (10, 10, 40, 40), 0.7), encode_mask(mask_b)),
    ]
    result = suppress_mask_duplicates(cands, CONFIG)
    assert [c.candidate_id for c, _ in result.kept] == ["a"]
    assert len(result.events) == 1
    assert result.events[0].stage == "mask"
    degraded = suppress_mask_duplicates(
        [
            (candidate("a", "cube", (10, 10, 40, 40), 0.8), None),
            (candidate("b", "cube", (10, 10, 40, 40), 0.7), None),
        ],
        CONFIG,
    )
    assert len(degraded.kept) == 1


def test_targeted_ambiguity_rules():
    processor = QueryProcessor(CONFIG)
    plan = processor.process(
        mode="TARGETED",
        queries=["red cube", "blue cylinder", "green block"],
    )
    mask = MaskRLE(width=10, height=10, counts=(0, 100))
    detections = [
        detection(
            "d1",
            "cube",
            (10, 10, 20, 20),
            0.60,
            color="red",
            query="red cube",
            query_index=0,
            mask=mask,
        ),
        detection(
            "d2",
            "cube",
            (30, 10, 40, 20),
            0.55,
            color="red",
            query="red cube",
            query_index=0,
            mask=mask,
        ),
        detection(
            "d3",
            "cylinder",
            (50, 10, 60, 20),
            0.70,
            color="blue",
            query="blue cylinder",
            query_index=1,
            mask=mask,
        ),
        detection(
            "d4",
            "cylinder",
            (70, 10, 80, 20),
            0.40,
            color="red",
            query="blue cylinder",  # color-incompatible candidate excluded
            query_index=1,
            mask=mask,
        ),
        detection(
            "d5",
            "cube",
            (10, 30, 20, 40),
            0.55,
            color="green",
            query="green block",
            query_index=2,
            mask=mask,
        ),
        detection(
            "d6",
            "rectangular_block",
            (30, 30, 40, 40),
            0.52,
            color="green",
            query="green block",
            query_index=2,
            mask=mask,
        ),
    ]
    infos = evaluate_query_ambiguity(detections, plan, CONFIG, mode="TARGETED")
    by_query = {info.query: info for info in infos}
    assert by_query["red cube"].ambiguous is True
    assert by_query["red cube"].candidate_detection_ids == ("d1", "d2")
    assert "confidence_margin" in by_query["red cube"].reason
    assert by_query["blue cylinder"].ambiguous is False
    assert by_query["blue cylinder"].candidate_detection_ids == ("d3",)
    assert by_query["green block"].ambiguous is True
    assert "multiple_candidate_categories" in by_query["green block"].reason
    assert evaluate_query_ambiguity(detections, plan, CONFIG, mode="INVENTORY") == []


def test_ambiguity_no_matching_detection_and_clear_margin():
    processor = QueryProcessor(CONFIG)
    plan = processor.process(mode="TARGETED", queries=["yellow cube"])
    info = evaluate_query_ambiguity([], plan, CONFIG, mode="TARGETED")[0]
    assert info.ambiguous is False
    assert info.reason == "no_matching_detection"
    mask = MaskRLE(width=4, height=4, counts=(0, 16))
    dets = [
        detection(
            "d1",
            "cube",
            (0, 0, 10, 10),
            0.9,
            color="yellow",
            query="yellow cube",
            query_index=0,
            mask=mask,
        ),
        detection(
            "d2",
            "cube",
            (20, 0, 30, 10),
            0.4,
            color="yellow",
            query="yellow cube",
            query_index=0,
            mask=mask,
        ),
    ]
    info = evaluate_query_ambiguity(dets, plan, CONFIG, mode="TARGETED")[0]
    assert info.ambiguous is False
    assert "clear_score_separation" in info.reason
    assert info.score_margin == pytest.approx(0.5)


def test_ambiguity_info_serialization():
    info = AmbiguityInfo(
        query="red cube",
        ambiguous=True,
        candidate_detection_ids=("d1", "d2"),
        candidate_scores=(0.6, 0.5),
        reason="margin",
        score_margin=0.1,
        requested_color="red",
        candidate_categories=("cube", "cube"),
    )
    payload = info.to_dict()
    assert payload["ambiguous"] is True
    assert payload["candidate_scores"] == [0.6, 0.5]
