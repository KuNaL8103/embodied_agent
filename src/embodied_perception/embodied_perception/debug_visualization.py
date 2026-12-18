"""Debug overlay rendering from genuine perception results."""

from __future__ import annotations

from typing import Any

import numpy as np

from .configuration import PerceptionConfig
from .image_utils import validate_rgb_uint8
from .mask_codec import decode_mask
from .types import PerceptionResult

_PALETTE = [
    (255, 64, 64),
    (64, 140, 255),
    (255, 210, 64),
    (64, 210, 120),
    (200, 120, 255),
    (255, 150, 64),
    (64, 220, 220),
    (255, 110, 180),
]


def _normalize_detections_payload(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, PerceptionResult):
        return [d.to_dict() for d in payload.detections]
    if isinstance(payload, dict):
        return [dict(d) for d in payload.get("detections", [])]
    return []


def render_debug_image(
    rgb_image: np.ndarray,
    result: PerceptionResult | dict[str, Any],
    config: PerceptionConfig,
    *,
    title: str | None = None,
) -> np.ndarray:
    """Overlay detections/masks/labels/colors/ambiguity onto the exact source RGB."""

    from PIL import Image, ImageDraw

    image = validate_rgb_uint8(rgb_image)
    height, width = image.shape[:2]
    overlay = image.astype(np.float32).copy()
    cfg = config.debug_image
    alpha = float(cfg.mask_alpha)
    detections = _normalize_detections_payload(result)
    for index, detection in enumerate(detections):
        mask_payload = detection.get("mask")
        if not isinstance(mask_payload, dict) or not detection.get("mask_valid", True):
            continue
        try:
            mask = decode_mask(mask_payload)
        except Exception:  # noqa: BLE001
            continue
        if mask.shape != (height, width):
            continue
        color = np.asarray(_PALETTE[index % len(_PALETTE)], dtype=np.float32)
        overlay[mask] = (1.0 - alpha) * overlay[mask] + alpha * color
    canvas = Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(canvas)
    for index, detection in enumerate(detections):
        color = _PALETTE[index % len(_PALETTE)]
        bbox = detection.get("bbox_xyxy", [0.0, 0.0, 0.0, 0.0])
        x1, y1, x2, y2 = (float(v) for v in bbox)
        x1 = float(np.clip(x1, 0, width - 1))
        y1 = float(np.clip(y1, 0, height - 1))
        x2 = float(np.clip(x2, 0, width - 1))
        y2 = float(np.clip(y2, 0, height - 1))
        draw.rectangle([x1, y1, x2, y2], outline=color, width=int(cfg.box_thickness))
        if detection.get("border_truncated", False):
            draw.line([(x1, y1), (x2, y2)], fill=(255, 255, 255), width=1)
        mask_valid = bool(detection.get("mask_valid", detection.get("mask") is not None))
        mask_text = "MASK" if mask_valid else "NO_MASK"
        ambiguity = detection.get("ambiguity")
        ambiguous_text = (
            " AMBIGUOUS" if isinstance(ambiguity, dict) and ambiguity.get("ambiguous") else ""
        )
        color_info = detection.get("color") or {}
        caption = (
            f"{detection.get('detection_id', '')}: {detection.get('label', '')} "
            f"[q='{detection.get('matched_query', '')}'] "
            f"{float(detection.get('confidence', 0.0)):.2f} "
            f"color={color_info.get('label', 'unknown')}"
            f"({float(color_info.get('confidence', 0.0)):.2f}) {mask_text}"
            f"{ambiguous_text}"
        )
        flags = [str(flag) for flag in detection.get("flags", []) if flag]
        if flags:
            caption += " flags=" + ",".join(flags)
        text_x = float(np.clip(x1, 0, max(0.0, width - 4.0)))
        text_y = float(max(0.0, y1 - 12.0))
        text_width = 6.2 * len(caption) + 4.0
        draw.rectangle(
            [text_x, text_y, min(float(width), text_x + text_width), text_y + 12.0],
            fill=color,
        )
        draw.text((text_x + 2.0, text_y + 1.0), caption, fill=(0, 0, 0))
    if title:
        draw.rectangle([0, height - 14, min(width, 8 * len(title) + 6), height], fill=(0, 0, 0))
        draw.text((2, height - 13), title, fill=(255, 255, 255))
    return np.asarray(canvas, dtype=np.uint8)
