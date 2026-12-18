"""Deterministic classical color classification from predicted mask pixels."""

from __future__ import annotations

from typing import Any

import numpy as np

from .configuration import ColorConfig, PerceptionConfig
from .types import ColorEstimate, PerceptionError


class ColorClassifier:
    """HSV/Lab rule-based classifier over RGB pixels belonging to a mask.

    No learned classifier or simulator material color information is used.
    Specular highlights are rejected, masks are eroded to reduce background
    contamination, and ambiguity/unknown states are reported explicitly.
    """

    def __init__(self, config: PerceptionConfig) -> None:
        self.config = config
        self.cfg: ColorConfig = config.color
        self._palette_lab = self._build_palette_lab()

    @staticmethod
    def _build_palette_lab() -> dict[str, np.ndarray]:
        # Populated lazily with cv2 in classify; placeholder for typing.
        return {}

    def classify(self, rgb_image: np.ndarray, mask: np.ndarray) -> ColorEstimate:
        import cv2

        if not self._palette_lab:
            palette_lab: dict[str, np.ndarray] = {}
            for name, rgb in self.cfg.palette.items():
                patch = np.asarray([[rgb]], dtype=np.uint8)  # type: ignore[list-item]
                lab = cv2.cvtColor(patch, cv2.COLOR_RGB2LAB)[0, 0].astype(float)
                palette_lab[name] = lab
            self._palette_lab = palette_lab
        image = np.asarray(rgb_image)
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise PerceptionError(
                "INVALID_IMAGE",
                f"color classifier expects RGB uint8 image, got {image.shape} {image.dtype}",
                stage="color_classification",
            )
        mask_array = np.asarray(mask)
        if mask_array.shape != image.shape[:2] or mask_array.dtype != np.bool_:
            raise PerceptionError(
                "INVALID_MASK",
                "color classifier expects boolean mask matching image shape",
                stage="color_classification",
            )
        total_mask_pixels = int(mask_array.sum())
        if total_mask_pixels < self.cfg.min_mask_pixels:
            return ColorEstimate(
                label=self.cfg.unknown_label,
                confidence=0.0,
                unknown=True,
                ambiguous=False,
                stats={
                    "mask_pixels": total_mask_pixels,
                    "selected_pixels": 0,
                    "reason": "mask_too_small",
                },
            )
        erosion = int(self.cfg.erosion_pixels)
        work_mask = mask_array
        if erosion > 0:
            kernel_size = 2 * erosion + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
            eroded = cv2.erode(mask_array.astype(np.uint8), kernel, iterations=1).astype(bool)
            if int(eroded.sum()) >= self.cfg.min_mask_pixels:
                work_mask = eroded
        pixels = image[work_mask]
        if pixels.size == 0:
            return ColorEstimate(
                label=self.cfg.unknown_label,
                confidence=0.0,
                unknown=True,
                ambiguous=False,
                stats={"mask_pixels": total_mask_pixels, "selected_pixels": 0},
            )
        hsv_pixels = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV).reshape(-1, 3)
        hue_deg = hsv_pixels[:, 0].astype(float) * 2.0
        sat = hsv_pixels[:, 1].astype(float)
        val = hsv_pixels[:, 2].astype(float)
        specular = (val >= self.cfg.specular_value_threshold) & (
            sat <= self.cfg.specular_saturation_threshold
        )
        keep = ~specular
        if int(keep.sum()) < self.cfg.min_mask_pixels:
            keep = np.ones_like(specular, dtype=bool)
            specular[:] = False
        pixels = pixels[keep]
        hue_deg = hue_deg[keep]
        sat = sat[keep]
        val = val[keep]
        selected = int(pixels.shape[0])
        median_rgb = np.median(pixels, axis=0)
        median_hsv = cv2.cvtColor(
            np.asarray([[np.round(median_rgb)]], dtype=np.uint8), cv2.COLOR_RGB2HSV
        )[0, 0].astype(float)
        median_lab = cv2.cvtColor(
            np.asarray([[np.round(median_rgb)]], dtype=np.uint8), cv2.COLOR_RGB2LAB
        )[0, 0].astype(float)
        palette_distances = {
            name: float(np.linalg.norm(median_lab - lab))
            for name, lab in sorted(self._palette_lab.items())
        }
        nearest_palette = min(palette_distances.items(), key=lambda item: (item[1], item[0]))[0]
        achromatic_fraction = float((sat < self.cfg.low_saturation_threshold).mean())
        if achromatic_fraction >= self.cfg.mixed_color_min_fraction:
            median_v = float(np.median(val))
            if median_v < self.cfg.dark_value_threshold:
                label = "black"
            elif median_v >= self.cfg.white_value_threshold:
                label = "white"
            else:
                label = "gray"
            confidence = float(max(0.0, min(1.0, achromatic_fraction * 0.95)))
            stats = {
                "mask_pixels": total_mask_pixels,
                "eroded_mask_pixels": int(work_mask.sum()),
                "selected_pixels": selected,
                "specular_excluded_pixels": int(specular.sum()),
                "achromatic_fraction": round(achromatic_fraction, 6),
                "median_value": round(median_v, 2),
                "median_rgb": [float(round(v, 2)) for v in median_rgb],
                "median_hsv_opencv": [float(round(v, 2)) for v in median_hsv],
                "median_lab_opencv": [float(round(v, 2)) for v in median_lab],
                "nearest_palette_reference": nearest_palette,
                "palette_lab_distance": round(
                    float(palette_distances.get(nearest_palette, 0.0)), 4
                ),
            }
            return ColorEstimate(
                label=label,
                confidence=confidence,
                unknown=False,
                ambiguous=False,
                stats=stats,
            )
        votes = self._classify_pixels(hue_deg, sat, val)
        labels = list(votes.keys())
        counts = {label: int(votes[label]) for label in labels if votes[label] > 0}
        if not counts:
            return ColorEstimate(
                label=self.cfg.unknown_label,
                confidence=0.0,
                unknown=True,
                ambiguous=False,
                stats={"mask_pixels": total_mask_pixels, "selected_pixels": selected},
            )
        ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        top_label, top_count = ordered[0]
        second_label, second_count = ordered[1] if len(ordered) > 1 else ("", 0)
        top_fraction = float(top_count / selected)
        second_fraction = float(second_count / selected)
        confidence = float(max(0.0, min(1.0, top_fraction * (1.0 - second_fraction))))
        ambiguous = bool(
            top_fraction < self.cfg.mixed_color_min_fraction
            or confidence < self.cfg.color_confidence_min
        )
        stats: dict[str, Any] = {
            "mask_pixels": total_mask_pixels,
            "eroded_mask_pixels": int(work_mask.sum()),
            "selected_pixels": selected,
            "specular_excluded_pixels": int(specular.sum()),
            "top_label": top_label,
            "top_label_fraction": round(top_fraction, 6),
            "second_label": second_label,
            "second_label_fraction": round(second_fraction, 6),
            "label_fractions": {
                label: round(float(count / selected), 6) for label, count in ordered
            },
            "median_rgb": [float(round(v, 2)) for v in median_rgb],
            "median_hsv_opencv": [float(round(v, 2)) for v in median_hsv],
            "median_lab_opencv": [float(round(v, 2)) for v in median_lab],
            "nearest_palette_reference": nearest_palette,
            "palette_lab_distance": round(float(palette_distances.get(nearest_palette, 0.0)), 4),
        }
        if ambiguous:
            return ColorEstimate(
                label=self.cfg.unknown_label,
                confidence=confidence,
                unknown=True,
                ambiguous=True,
                stats=stats,
            )
        return ColorEstimate(
            label=top_label,
            confidence=confidence,
            unknown=False,
            ambiguous=False,
            stats=stats,
        )

    def _classify_pixels(
        self, hue_deg: np.ndarray, sat: np.ndarray, val: np.ndarray
    ) -> dict[str, int]:
        votes: dict[str, int] = {
            name: 0
            for name in (*self.cfg.hue_sectors_deg.keys(), "brown", "white", "black", "gray")
        }
        votes.setdefault("unknown", 0)
        for hue, saturation, brightness in zip(hue_deg, sat, val, strict=True):
            if saturation < self.cfg.low_saturation_threshold:
                if brightness < self.cfg.dark_value_threshold:
                    votes["black"] += 1
                elif brightness >= self.cfg.white_value_threshold:
                    votes["white"] += 1
                else:
                    votes["gray"] += 1
                continue
            sector_label: str | None = None
            for label, sectors in self.cfg.hue_sectors_deg.items():
                for low, high in sectors:
                    if low <= hue < high or (high == 360.0 and hue == 360.0):
                        sector_label = label
                        break
                if sector_label is not None:
                    break
            if sector_label is None:
                # Angled wrap-around fallback; nearest hue center.
                sector_label = self._nearest_sector(hue)
            if sector_label == "orange" and brightness < self.cfg.brown_max_value:
                sector_label = "brown"
            elif sector_label == "red" and brightness < self.cfg.brown_max_value and hue >= 0.0:
                # Dark red/brown boundary.
                if hue < 30.0 or hue > 330.0:
                    sector_label = "brown"
            votes[sector_label] = votes.get(sector_label, 0) + 1
        return votes

    def _nearest_sector(self, hue: float) -> str:
        best_label = "unknown"
        best_distance = 1e9
        for label, sectors in self.cfg.hue_sectors_deg.items():
            for low, high in sectors:
                center = 0.5 * (low + high)
                distance = min(abs(hue - center), 360.0 - abs(hue - center))
                if distance < best_distance:
                    best_distance = distance
                    best_label = label
        return best_label
