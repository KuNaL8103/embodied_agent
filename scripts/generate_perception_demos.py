#!/usr/bin/env python3
"""Generate curated public perception figures from genuine saved model evidence.

No predictions are fabricated or manually corrected; overlays are rendered
directly from saved real-model outputs and their exact source observations.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for relative in ("src/embodied_perception", "src/embodied_eval"):
    path = str(REPO_ROOT / relative)
    if path not in sys.path:
        sys.path.insert(0, path)

ARTIFACTS = REPO_ROOT / "artifacts/perception"
MEDIA = REPO_ROOT / "docs/media"
DEMO_EVIDENCE = ARTIFACTS / "demos"


def _find_scene_evidence(seed: int) -> dict[str, Any] | None:
    candidates = [
        ARTIFACTS / "final" / "ros" / "scenes" / f"seed_{seed}.json",
        ARTIFACTS / "final" / "ros_free" / "scenes" / f"seed_{seed}.json",
        ARTIFACTS / "calibration" / "ros" / "scenes" / f"seed_{seed}.json",
        ARTIFACTS / "calibration" / "ros_free" / "scenes" / f"seed_{seed}.json",
    ]
    for record_path in candidates:
        if not record_path.is_file():
            continue
        record = json.loads(record_path.read_text(encoding="utf-8"))
        evidence = record.get("evidence") or {}
        if not evidence.get("predictions_path") or not evidence.get("rgb_path"):
            continue
        predictions_path = REPO_ROOT / evidence["predictions_path"]
        rgb_path = REPO_ROOT / evidence["rgb_path"]
        if not predictions_path.is_file() or not rgb_path.is_file():
            continue
        return {
            "record": record,
            "predictions_path": predictions_path,
            "rgb_path": rgb_path,
            "predictions": json.loads(predictions_path.read_text(encoding="utf-8")),
        }
    return None


def _save_png(image: Any, path: Path, *, max_width: int | None = None) -> None:

    if max_width and image.width > max_width:
        ratio = max_width / image.width
        image = image.resize((max_width, int(round(image.height * ratio))))
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG", optimize=True)


def _render_concise(
    rgb: np.ndarray,
    detections: list[dict[str, Any]],
    *,
    title: str,
    mask_alpha: float = 0.35,
    include_query: bool = False,
) -> np.ndarray:
    """Render saved genuine predictions with readable concise labels."""

    from PIL import Image, ImageDraw

    from embodied_perception.mask_codec import decode_mask

    palette = [
        (255, 64, 64),
        (64, 140, 255),
        (255, 210, 64),
        (64, 210, 120),
        (200, 120, 255),
        (255, 150, 64),
        (64, 220, 220),
        (255, 110, 180),
    ]
    height, width = rgb.shape[:2]
    overlay = rgb.astype(np.float32).copy()
    for index, detection in enumerate(detections):
        mask_payload = detection.get("mask")
        if not detection.get("mask_valid") or not isinstance(mask_payload, dict):
            continue
        try:
            mask = decode_mask(mask_payload)
        except Exception:  # noqa: BLE001
            continue
        if mask.shape != (height, width):
            continue
        color = np.asarray(palette[index % len(palette)], dtype=np.float32)
        overlay[mask] = (1.0 - mask_alpha) * overlay[mask] + mask_alpha * color
    canvas = Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(canvas)
    for index, detection in enumerate(detections):
        color = palette[index % len(palette)]
        x1, y1, x2, y2 = (float(v) for v in detection.get("bbox_xyxy", [0, 0, 0, 0]))
        x1 = float(np.clip(x1, 0, width - 1))
        y1 = float(np.clip(y1, 0, height - 1))
        x2 = float(np.clip(x2, 0, width - 1))
        y2 = float(np.clip(y2, 0, height - 1))
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        color_info = detection.get("color") or {}
        caption = (
            f"{detection.get('label', '')} | {color_info.get('label', 'unknown')} | "
            f"{float(detection.get('confidence', 0.0)):.2f}"
        )
        if include_query and detection.get("matched_query"):
            caption = f"{detection['matched_query']} -> {caption}"
        if len(caption) > 38:
            caption = caption[:35] + "..."
        text_x = float(np.clip(x1, 0, max(0.0, width - 180.0)))
        text_y = float(max(0.0, y1 - 12.0))
        text_width = 6.2 * len(caption) + 4.0
        draw.rectangle(
            [text_x, text_y, min(float(width), text_x + text_width), text_y + 12.0],
            fill=color,
        )
        draw.text((text_x + 2.0, text_y + 1.0), caption, fill=(0, 0, 0))
    if title:
        draw.rectangle([0, height - 15, width, height], fill=(0, 0, 0))
        draw.text((3, height - 13), title, fill=(255, 255, 255))
    return np.asarray(canvas, dtype=np.uint8)


def _compose_overlay(evidence: dict[str, Any], *, title: str, mode: str) -> np.ndarray:
    from PIL import Image

    rgb = np.asarray(Image.open(evidence["rgb_path"]).convert("RGB"), dtype=np.uint8)
    detections = list(evidence["predictions"].get("detections", []))
    if mode == "segmentation":
        # Instance segmentation figure emphasizes masks from genuine SAM 2.1
        # outputs and omits query strings to reduce clutter.
        return _render_concise(rgb, detections, title=title, mask_alpha=0.52, include_query=False)
    return _render_concise(rgb, detections, title=title, mask_alpha=0.28, include_query=False)


def _make_color_figure(evidence: dict[str, Any], path: Path) -> None:
    from PIL import Image, ImageDraw

    from embodied_perception.mask_codec import decode_mask

    rgb = np.asarray(Image.open(evidence["rgb_path"]).convert("RGB"), dtype=np.uint8)
    payload = evidence["predictions"]
    detections = [
        d
        for d in payload.get("detections", [])
        if d.get("mask_valid") and d.get("mask") is not None
    ][:6]
    if not detections:
        raise RuntimeError("no masked detections available for color figure")
    cell_w, cell_h = 210, 185
    cols = min(3, len(detections))
    rows = int(np.ceil(len(detections) / cols))
    canvas = Image.new("RGB", (cols * cell_w, rows * cell_h + 28), (245, 245, 245))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, canvas.width, 28], fill=(25, 25, 30))
    draw.text(
        (8, 7),
        "Deterministic mask color classification (genuine model masks and RGB pixels)",
        fill=(255, 255, 255),
    )
    for index, detection in enumerate(detections):
        x1, y1, x2, y2 = (int(round(float(v))) for v in detection["bbox_xyxy"])
        pad = 8
        x1 = max(0, x1 - pad)
        y1 = max(0, y1 - pad)
        x2 = min(rgb.shape[1], x2 + pad)
        y2 = min(rgb.shape[0], y2 + pad)
        crop = Image.fromarray(rgb[y1:y2, x1:x2])
        mask = decode_mask(detection["mask"])[y1:y2, x1:x2]
        crop_arr = np.asarray(crop, dtype=np.float32).copy()
        crop_arr[~mask] = 0.35 * crop_arr[~mask] + 0.65 * 245.0
        crop = Image.fromarray(np.clip(crop_arr, 0, 255).astype(np.uint8))
        crop.thumbnail((cell_w - 16, 112))
        col = index % cols
        row = index // cols
        ox = col * cell_w + (cell_w - crop.width) // 2
        oy = 28 + row * cell_h + 6
        canvas.paste(crop, (ox, oy))
        color = detection.get("color") or {}
        label = detection.get("label", "")
        text = (
            f"{label} | color={color.get('label', 'unknown')} "
            f"({float(color.get('confidence', 0.0)):.2f})"
        )
        draw.text((col * cell_w + 8, 28 + row * cell_h + 124), text, fill=(20, 20, 20))
        draw.text(
            (col * cell_w + 8, 28 + row * cell_h + 142),
            f"conf={float(detection.get('confidence', 0.0)):.2f} "
            f"q={float(detection.get('mask_quality') or 0.0):.2f}",
            fill=(70, 70, 70),
        )
        draw.text(
            (col * cell_w + 8, 28 + row * cell_h + 158),
            f"query='{detection.get('matched_query', '')}'",
            fill=(70, 70, 70),
        )
    _save_png(canvas, path, max_width=720)


def _make_targeted_figure(path: Path) -> None:
    from PIL import Image

    targeted_dir = ARTIFACTS / "targeted"
    preferred_ids = [
        "targeted_1011_novel_absent_unsupported",
        "targeted_1013_fruit_and_block",
        "targeted_1014_cup_and_irregular",
    ]
    panels = []
    for request_id in preferred_ids:
        rgb_path = targeted_dir / f"{request_id}_input_rgb.png"
        pred_path = targeted_dir / f"{request_id}_predictions.json"
        if not rgb_path.is_file() or not pred_path.is_file():
            continue
        rgb = np.asarray(Image.open(rgb_path).convert("RGB"), dtype=np.uint8)
        payload = json.loads(pred_path.read_text(encoding="utf-8"))
        queries = ", ".join(str(q) for q in payload.get("requested_queries", []))
        panels.append(
            _render_concise(
                rgb,
                list(payload.get("detections", [])),
                title=f"Targeted query: {queries}",
                mask_alpha=0.35,
                include_query=True,
            )
        )
    if not panels:
        raise RuntimeError("targeted validation predictions not found")
    width = 720
    resized = []
    for panel in panels:
        image = Image.fromarray(panel)
        ratio = width / image.width
        resized.append(image.resize((width, int(round(image.height * ratio)))))
    gap = 8
    total_h = sum(img.height for img in resized) + gap * (len(resized) - 1)
    canvas = Image.new("RGB", (width, total_h), (20, 20, 20))
    y = 0
    for image in resized:
        canvas.paste(image, (0, y))
        y += image.height + gap
    _save_png(canvas, path)


def _make_evaluation_figure(path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary_candidates = [
        ARTIFACTS / "final" / "ros" / f"summary_{_config_hash()[:12]}.json",
        ARTIFACTS / "final" / "ros_free" / f"summary_{_config_hash()[:12]}.json",
        *sorted((ARTIFACTS / "calibration" / "ros_free").glob("summary_*.json")),
        *sorted((ARTIFACTS / "calibration" / "ros").glob("summary_*.json")),
    ]
    summary_path = next((p for p in summary_candidates if p.is_file()), None)
    if summary_path is None:
        raise RuntimeError("no evaluation summary found for perception evaluation figure")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    aggregate = summary["metrics"]
    core = aggregate["core_recall_at_iou0_5"]
    per_category = aggregate["per_category"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), dpi=120)
    core_names = ["block_family", "cube", "rectangular_block", "cylinder", "container"]
    core_values = [float(core.get(name, 0.0)) for name in core_names]
    axes[0, 0].bar(
        core_names, core_values, color=["#2b6cb0", "#2f855a", "#38a169", "#805ad5", "#dd6b20"]
    )
    axes[0, 0].axhline(0.7, color="black", linestyle="--", linewidth=1, label="0.70 target")
    axes[0, 0].set_ylim(0.0, 1.05)
    axes[0, 0].set_ylabel("Recall@IoU0.5")
    axes[0, 0].set_title("Core category recall")
    axes[0, 0].tick_params(axis="x", labelrotation=15)
    axes[0, 0].legend(loc="lower right", fontsize=8)
    categories = sorted(
        [name for name, row in per_category.items() if int(row.get("visible_gt", 0)) > 0],
        key=lambda name: float(per_category[name].get("recall", 0.0)),
    )
    recalls = [float(per_category[name]["recall"]) for name in categories]
    precisions = [float(per_category[name]["precision"]) for name in categories]
    positions = np.arange(len(categories))
    axes[0, 1].barh(positions - 0.18, recalls, height=0.36, label="Recall", color="#3182ce")
    axes[0, 1].barh(positions + 0.18, precisions, height=0.36, label="Precision", color="#ed8936")
    axes[0, 1].set_yticks(positions)
    axes[0, 1].set_yticklabels(categories, fontsize=7)
    axes[0, 1].set_xlim(0.0, 1.05)
    axes[0, 1].set_title("Per-category precision and recall")
    axes[0, 1].legend(fontsize=8)
    mask = aggregate["mask"]
    color = aggregate["color"]
    metrics_labels = [
        "detection\nprecision",
        "detection\nrecall",
        "mask coverage\n(IoU>=0.5)",
        "matched mask\nIoU mean",
        "color accuracy\n(matched)",
        "object+color\nend-to-end",
    ]
    metrics_values = [
        float(aggregate["detection"]["precision"]),
        float(aggregate["detection"]["recall"]),
        float(mask["end_to_end_segmentation_coverage_iou0_5"]),
        float(mask["matched_mask_iou_mean"]),
        float(color["conditional_accuracy"]),
        float(color["end_to_end_object_and_color_rate"]),
    ]
    axes[1, 0].bar(
        metrics_labels,
        metrics_values,
        color=["#4a5568", "#2b6cb0", "#38a169", "#805ad5", "#d69e2e", "#c53030"],
    )
    axes[1, 0].set_ylim(0.0, 1.05)
    axes[1, 0].set_title("Overall perception metrics")
    axes[1, 0].tick_params(axis="x", labelsize=7)
    visibility = aggregate["visibility"]["groups"]
    vis_names = ["VISIBLE", "PARTIALLY_OCCLUDED"]
    vis_counts = [int(visibility.get(name, {}).get("gt_count", 0)) for name in vis_names]
    occ_count = int(visibility.get("FULLY_OCCLUDED", {}).get("gt_count", 0)) + int(
        visibility.get("OUT_OF_VIEW", {}).get("gt_count", 0)
    )
    axes[1, 1].bar(
        ["VISIBLE", "PARTIAL", "OCCLUDED/OUT"],
        [*vis_counts, occ_count],
        color=["#2f855a", "#d69e2e", "#718096"],
    )
    axes[1, 1].set_title(
        f"Visibility groups (scenes={aggregate['scene_count']}, failures={aggregate['failure_count']})"
    )
    axes[1, 1].set_ylabel("Ground-truth instances")
    fig.suptitle(
        "Perception evaluation (independent evaluator masks, "
        f"config {summary.get('config_hash', '')[:12]})"
    )
    fig.tight_layout()
    fig.savefig(path, format="png", dpi=120)
    plt.close(fig)


def _config_hash() -> str:
    from embodied_perception.configuration import load_perception_config

    return load_perception_config(REPO_ROOT / "config").config_hash


def main() -> int:
    from PIL import Image

    MEDIA.mkdir(parents=True, exist_ok=True)
    DEMO_EVIDENCE.mkdir(parents=True, exist_ok=True)
    scene_candidates = {
        "open_vocabulary_detection.png": (
            1011,
            "Open-vocabulary inventory detection (real Grounding DINO Tiny + SAM 2.1)",
        ),
        "instance_segmentation.png": (1013, "Real SAM 2.1 instance masks from detected boxes"),
    }
    try:
        for filename, (seed, title) in scene_candidates.items():
            evidence = _find_scene_evidence(seed)
            if evidence is None:
                print(f"SKIP {filename}: no saved scene evidence for seed {seed}")
                continue
            overlay = _compose_overlay(evidence, title=title, mode="detection")
            path = MEDIA / filename
            _save_png(Image.fromarray(overlay), path)
            json_path = DEMO_EVIDENCE / filename.replace(".png", ".json")
            json_path.write_text(
                json.dumps(
                    {
                        "seed": seed,
                        "source_rgb": str(evidence["rgb_path"].relative_to(REPO_ROOT)),
                        "source_predictions": str(
                            evidence["predictions_path"].relative_to(REPO_ROOT)
                        ),
                        "title": title,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            print(f"wrote {path} ({path.stat().st_size} bytes)")
        evidence = _find_scene_evidence(1014) or _find_scene_evidence(1011)
        if evidence is not None:
            color_path = MEDIA / "tabletop_color_classification.png"
            _make_color_figure(evidence, color_path)
            print(f"wrote {color_path} ({color_path.stat().st_size} bytes)")
        targeted_path = MEDIA / "targeted_object_queries.png"
        try:
            _make_targeted_figure(targeted_path)
            print(f"wrote {targeted_path} ({targeted_path.stat().st_size} bytes)")
        except Exception as exc:  # noqa: BLE001
            print(f"SKIP targeted figure: {exc}")
        eval_path = MEDIA / "perception_evaluation.png"
        try:
            _make_evaluation_figure(eval_path)
            print(f"wrote {eval_path} ({eval_path.stat().st_size} bytes)")
        except Exception as exc:  # noqa: BLE001
            print(f"SKIP evaluation figure: {exc}")
    except Exception as exc:  # noqa: BLE001
        print(f"demo generation failed: {type(exc).__name__}: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
