"""Loading and validation of perception configuration and resource profiles."""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .types import PerceptionError


class ConfigError(PerceptionError):
    def __init__(self, message: str, *, stage: str = "configuration") -> None:
        super().__init__("INVALID_CONFIGURATION", message, stage=stage)


@dataclass(frozen=True)
class CategoryConfig:
    canonical_phrases: dict[str, tuple[str, ...]]
    synonyms: dict[str, tuple[str, ...]]
    family_groups: dict[str, tuple[str, ...]]
    color_terms: tuple[str, ...]

    def canonical_for_text(self, normalized_text: str) -> tuple[str, str | None, str | None]:
        """Return (canonical_category, matched_phrase, requested_color).

        Matching scans phrases longest-first using word-boundary token matching.
        The first matched phrase determines the canonical category; remaining
        tokens are scanned for a requested color term.
        """

        tokens = _tokenize(normalized_text)
        candidates: list[tuple[int, str, str, tuple[str, ...]]] = []
        for category, phrases in self.canonical_phrases.items():
            for phrase in phrases:
                phrase_tokens = _tokenize(phrase)
                if not phrase_tokens:
                    continue
                candidates.append((-len(phrase_tokens), phrase, category, tuple(phrase_tokens)))
        candidates.sort(key=lambda item: (item[0], item[1], item[2]))
        matched_category = "unknown"
        matched_phrase: str | None = None
        matched_token_indices: set[int] = set()
        for _neg_len, phrase, category, phrase_tokens in candidates:
            positions = _find_token_sequence(tokens, list(phrase_tokens))
            if positions:
                matched_category = category
                matched_phrase = phrase
                matched_token_indices = set(positions[0])
                break
        requested_color = None
        for index, token in enumerate(tokens):
            if index in matched_token_indices:
                continue
            if token == "grey":
                token = "gray"
            if token in self.color_terms:
                requested_color = "gray" if token == "grey" else token
                break
        return matched_category, matched_phrase, requested_color

    def synonym_group(self, label: str) -> tuple[str, ...]:
        normalized = label.strip().lower()
        members = {normalized}
        for canonical, aliases in self.synonyms.items():
            if normalized == canonical or normalized in aliases:
                members.add(canonical)
                members.update(aliases)
        for group_members in self.family_groups.values():
            if normalized in group_members:
                # Do not merge specific subcategories in the same family for
                # duplicate suppression; only direct synonyms above.
                if normalized in ("block", "fruit", "ball"):
                    members.update(group_members)
        return tuple(sorted(members))


@dataclass(frozen=True)
class QueryConfig:
    max_queries_per_request: int
    max_query_chars: int
    max_prompt_tokens: int
    separator: str
    trailing_punctuation: str
    lowercase: bool
    drop_duplicate_queries: bool
    inventory_prompt_batches: tuple[tuple[str, ...], ...] = ()


@dataclass(frozen=True)
class DetectionConfig:
    backend: str
    model_id: str
    revision: str
    cache_subdir: str
    license: str
    device: str
    precision: str
    box_threshold: float
    text_threshold: float
    category_box_thresholds: dict[str, float]
    max_queries_per_batch: int
    max_detections_per_batch: int
    min_bbox_area_px: float
    min_bbox_side_px: float
    border_margin_px: float
    max_clipped_area_fraction: float
    max_bbox_area_fraction: float
    category_max_aspect_ratio: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class SegmentationConfig:
    backend: str
    model_id: str
    revision: str
    cache_subdir: str
    license: str
    device: str
    precision: str
    min_mask_area_px: int
    min_mask_quality: float
    min_mask_inside_box_fraction: float
    box_expansion_px: float
    max_mask_area_fraction: float
    max_boxes_per_prompt_batch: int
    keep_box_only_on_segmentation_failure: bool


@dataclass(frozen=True)
class DuplicateConfig:
    box_iou_threshold: float
    mask_iou_threshold: float
    same_synonym_group_only: bool
    preserve_nested_containers: bool
    nested_container_min_box_iou: float
    nested_max_area_ratio: float


@dataclass(frozen=True)
class AmbiguityConfig:
    min_candidates: int
    min_candidate_confidence: float
    confidence_separation_threshold: float
    color_compatibility_required: bool
    unknown_color_compatible: bool
    require_multiple_categories_flag: bool


@dataclass(frozen=True)
class ColorConfig:
    unknown_label: str
    erosion_pixels: int
    min_mask_pixels: int
    specular_value_threshold: int
    specular_saturation_threshold: int
    dark_value_threshold: int
    low_saturation_threshold: int
    white_value_threshold: int
    brown_max_value: int
    color_confidence_min: float
    mixed_color_min_fraction: float
    palette: dict[str, tuple[int, int, int]]
    hue_sectors_deg: dict[str, tuple[tuple[float, float], ...]]


@dataclass(frozen=True)
class RegionConfig:
    enabled: bool
    backend: str
    query_terms: tuple[str, ...]
    hue_bands_deg: dict[str, tuple[tuple[float, float], ...]]
    saturation_min: float
    value_min: float
    value_max: float
    min_area_px: int
    max_area_fraction: float
    min_rectangularity: float
    max_rectangularity: float
    min_solidity: float
    aspect_ratio_range: tuple[float, float]
    morph_kernel: int
    max_edge_density: float
    border_margin_px: float
    confidence: float


@dataclass(frozen=True)
class RgbdConfig:
    color_topic: str
    depth_topic: str
    color_info_topic: str
    depth_info_topic: str
    clock_topic: str
    diagnostics_topic: str
    color_encoding: str
    depth_encoding: str
    depth_units: str
    depth_aligned_with_color: bool
    optical_frame: str
    invalid_depth_handling: str
    optional_noise_model: str
    buffer_size: int
    max_observation_age_sim_s: float
    max_observation_age_wall_s: float
    fresh_for_manipulation_max_age_sim_s: float
    observation_wait_timeout_s: float
    require_depth_for_bundle: bool


@dataclass(frozen=True)
class ModelConfig:
    root_env: str
    default_model_root: str
    local_files_only: bool
    trust_remote_code: bool


@dataclass(frozen=True)
class WorkerConfig:
    mode: str
    startup_timeout_s: float
    default_timeout_s: float
    max_timeout_s: float
    cancel_terminate_grace_s: float
    shutdown_timeout_s: float
    cpu_threads: int
    reject_when_busy: bool
    max_pending_requests: int
    max_restarts_per_request: int


@dataclass(frozen=True)
class DebugImageConfig:
    topic: str
    enabled_default: bool
    box_thickness: int
    mask_alpha: float


@dataclass(frozen=True)
class ProfileConfig:
    profile: str
    torch_device: str
    allow_gpu: bool
    max_gpu_models_resident: int
    sequential_model_residency: bool
    release_models_after_inference: bool
    requires_measured_capacity: bool
    perception: dict[str, Any]
    resource_safety: dict[str, Any]
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PerceptionConfig:
    schema_version: int
    event_driven: bool
    stages: tuple[str, ...]
    inventory_vocabulary: tuple[str, ...]
    query: QueryConfig
    categories: CategoryConfig
    detection: DetectionConfig
    segmentation: SegmentationConfig
    duplicates: DuplicateConfig
    ambiguity: AmbiguityConfig
    color: ColorConfig
    region: RegionConfig
    rgbd: RgbdConfig
    models: ModelConfig
    default_profile: str
    verified_profiles: tuple[str, ...]
    unverified_profiles: tuple[str, ...]
    worker: WorkerConfig
    debug_image: DebugImageConfig
    outputs: dict[str, str]
    config_path: str
    config_hash: str


def find_project_root(start: Path | None = None) -> Path:
    if start is not None:
        candidate = Path(start).resolve()
        if (candidate / "config").is_dir():
            return candidate
        for parent in candidate.parents:
            if (parent / "config").is_dir():
                return parent
    env_root = os.environ.get("EMBODIED_AGENT_ROOT")
    if env_root and (Path(env_root) / "config").is_dir():
        return Path(env_root).resolve()
    here = Path(__file__).resolve()
    for parent in [here, *here.parents]:
        if (parent / "config").is_dir():
            return parent
    raise ConfigError("could not locate repository config directory")


def default_config_dir() -> Path:
    env_root = os.environ.get("EMBODIED_AGENT_ROOT")
    candidates: list[Path] = []
    if env_root:
        candidates.append(Path(env_root) / "config")
    try:
        candidates.append(find_project_root() / "config")
    except ConfigError:
        pass
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidates.append(parent / "config")
        candidates.append(parent / "share" / "embodied_perception" / "config")
    for candidate in candidates:
        if (candidate / "perception.yaml").is_file():
            return candidate.resolve()
    raise ConfigError(
        "could not locate perception.yaml; set EMBODIED_AGENT_ROOT or pass config_dir"
    )


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"configuration file not found: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"top-level YAML mapping expected in {path}")
    return data


def _require(mapping: Any, keys: tuple[str, ...], context: str) -> None:
    if not isinstance(mapping, dict):
        raise ConfigError(f"{context} must be a mapping")
    missing = [key for key in keys if key not in mapping]
    if missing:
        raise ConfigError(f"{context} is missing required keys: {', '.join(missing)}")


def _finite(value: Any, context: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{context} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ConfigError(f"{context} must be finite")
    if minimum is not None and number < minimum:
        raise ConfigError(f"{context} must be >= {minimum}")
    return number


def _positive_int(value: Any, context: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ConfigError(f"{context} must be an integer >= {minimum}")
    return int(value)


def _string_list(value: Any, context: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value or not all(isinstance(v, str) for v in value):
        raise ConfigError(f"{context} must be a non-empty list of strings")
    return tuple(str(v).strip() for v in value if str(v).strip())


def _tokenize(text: str) -> list[str]:
    import re

    normalized = text.strip().lower().replace("-", " ")
    normalized = re.sub(r"[^a-z0-9_ ]+", " ", normalized)
    return [token for token in normalized.replace("_", " ").split() if token]


def _find_token_sequence(tokens: list[str], sequence: list[str]) -> list[list[int]]:
    matches: list[list[int]] = []
    if not sequence or len(sequence) > len(tokens):
        return matches
    for start in range(len(tokens) - len(sequence) + 1):
        if tokens[start : start + len(sequence)] == sequence:
            matches.append(list(range(start, start + len(sequence))))
    return matches


def _parse_categories(block: dict[str, Any]) -> CategoryConfig:
    _require(block, ("canonical_phrases", "synonyms", "family_groups", "color_terms"), "categories")
    canonical_phrases: dict[str, tuple[str, ...]] = {}
    for category, phrases in block["canonical_phrases"].items():
        canonical_phrases[str(category)] = _string_list(
            phrases, f"categories.canonical_phrases.{category}"
        )
    synonyms: dict[str, tuple[str, ...]] = {}
    for canonical, aliases in block["synonyms"].items():
        if not isinstance(aliases, list) or not all(isinstance(v, str) for v in aliases):
            raise ConfigError(f"categories.synonyms.{canonical} must be a list of strings")
        synonyms[str(canonical)] = tuple(str(v).strip().lower() for v in aliases)
    family_groups: dict[str, tuple[str, ...]] = {}
    for group, members in block["family_groups"].items():
        family_groups[str(group)] = _string_list(members, f"categories.family_groups.{group}")
    color_terms = tuple(
        v.lower() for v in _string_list(block["color_terms"], "categories.color_terms")
    )
    return CategoryConfig(canonical_phrases, synonyms, family_groups, color_terms)


def _parse_color_config(block: dict[str, Any]) -> ColorConfig:
    _require(
        block,
        (
            "unknown_label",
            "erosion_pixels",
            "min_mask_pixels",
            "specular_value_threshold",
            "specular_saturation_threshold",
            "dark_value_threshold",
            "low_saturation_threshold",
            "white_value_threshold",
            "brown_max_value",
            "color_confidence_min",
            "mixed_color_min_fraction",
            "palette",
            "hue_sectors_deg",
        ),
        "color_classifier",
    )
    palette: dict[str, tuple[int, int, int]] = {}
    for name, rgb in block["palette"].items():
        if (
            not isinstance(rgb, list)
            or len(rgb) != 3
            or any(not isinstance(v, (int, float)) or isinstance(v, bool) for v in rgb)
            or any(v < 0 or v > 255 for v in rgb)
        ):
            raise ConfigError(f"color_classifier.palette.{name} must be RGB ints in [0, 255]")
        palette[str(name)] = (int(rgb[0]), int(rgb[1]), int(rgb[2]))
    sectors: dict[str, tuple[tuple[float, float], ...]] = {}
    for name, ranges in block["hue_sectors_deg"].items():
        parsed: list[tuple[float, float]] = []
        if not isinstance(ranges, list):
            raise ConfigError(f"color_classifier.hue_sectors_deg.{name} must be a list")
        for pair in ranges:
            if not isinstance(pair, list) or len(pair) != 2:
                raise ConfigError(f"hue sector for {name} must be [min, max]")
            low = _finite(pair[0], f"hue_deg.{name}[0]")
            high = _finite(pair[1], f"hue_deg.{name}[1]")
            if not 0.0 <= low < high <= 360.0:
                raise ConfigError(f"invalid hue sector for {name}: {pair}")
            parsed.append((low, high))
        sectors[str(name)] = tuple(parsed)
    confidence_min = _finite(block["color_confidence_min"], "color_classifier.color_confidence_min")
    if not 0.0 <= confidence_min <= 1.0:
        raise ConfigError("color_classifier.color_confidence_min must be in [0, 1]")
    mixed_min = _finite(
        block["mixed_color_min_fraction"], "color_classifier.mixed_color_min_fraction"
    )
    if not 0.0 < mixed_min <= 1.0:
        raise ConfigError("color_classifier.mixed_color_min_fraction must be in (0, 1]")
    return ColorConfig(
        unknown_label=str(block["unknown_label"]),
        erosion_pixels=_positive_int(
            block["erosion_pixels"], "color_classifier.erosion_pixels", minimum=0
        ),
        min_mask_pixels=_positive_int(block["min_mask_pixels"], "color_classifier.min_mask_pixels"),
        specular_value_threshold=_positive_int(
            block["specular_value_threshold"], "color_classifier.specular_value_threshold"
        ),
        specular_saturation_threshold=_positive_int(
            block["specular_saturation_threshold"],
            "color_classifier.specular_saturation_threshold",
        ),
        dark_value_threshold=_positive_int(
            block["dark_value_threshold"], "color_classifier.dark_value_threshold"
        ),
        low_saturation_threshold=_positive_int(
            block["low_saturation_threshold"], "color_classifier.low_saturation_threshold"
        ),
        white_value_threshold=_positive_int(
            block["white_value_threshold"], "color_classifier.white_value_threshold"
        ),
        brown_max_value=_positive_int(block["brown_max_value"], "color_classifier.brown_max_value"),
        color_confidence_min=confidence_min,
        mixed_color_min_fraction=mixed_min,
        palette=palette,
        hue_sectors_deg=sectors,
    )


def load_perception_config(
    config_dir: Path | str | None = None,
    *,
    config_file: Path | str | None = None,
) -> PerceptionConfig:
    cfg_dir = Path(config_dir) if config_dir is not None else default_config_dir()
    path = Path(config_file) if config_file is not None else cfg_dir / "perception.yaml"
    data = _load_yaml(path)
    _require(data, ("perception",), "perception config")
    block = data["perception"]
    _require(
        block,
        (
            "schema_version",
            "event_driven",
            "stages",
            "inventory_vocabulary",
            "query",
            "categories",
            "detection",
            "segmentation",
            "postprocessing",
            "color_classifier",
            "region_detector",
            "rgbd",
            "models",
            "profiles",
            "worker",
            "debug_image",
            "outputs",
        ),
        "perception section",
    )
    if block["event_driven"] is not True:
        raise ConfigError("perception.event_driven must be true")
    stages = tuple(str(v) for v in _string_list(block["stages"], "perception.stages"))
    for required_stage in ("inventory_pass", "targeted_detection"):
        if required_stage not in stages:
            raise ConfigError(f"perception.stages must include {required_stage!r}")
    inventory = tuple(
        str(v).strip()
        for v in _string_list(block["inventory_vocabulary"], "perception.inventory_vocabulary")
    )
    query_block = block["query"]
    _require(
        query_block,
        (
            "max_queries_per_request",
            "max_query_chars",
            "max_prompt_tokens",
            "separator",
            "trailing_punctuation",
            "lowercase",
            "drop_duplicate_queries",
        ),
        "perception.query",
    )
    inventory_prompt_batches: list[tuple[str, ...]] = []
    if "inventory_prompt_batches" in query_block:
        raw_batches = query_block["inventory_prompt_batches"]
        if not isinstance(raw_batches, list) or not raw_batches:
            raise ConfigError("query.inventory_prompt_batches must be a non-empty list")
        for index, group in enumerate(raw_batches):
            if (
                not isinstance(group, list)
                or not group
                or not all(isinstance(v, str) and v.strip() for v in group)
            ):
                raise ConfigError(
                    f"query.inventory_prompt_batches[{index}] must be a non-empty string list"
                )
            inventory_prompt_batches.append(tuple(v.strip() for v in group))
        known = {phrase.strip().lower() for phrase in inventory}
        covered: list[str] = []
        for group in inventory_prompt_batches:
            for phrase in group:
                if phrase.lower() not in known:
                    raise ConfigError(
                        f"query.inventory_prompt_batches phrase {phrase!r} is not in "
                        "inventory_vocabulary"
                    )
                covered.append(phrase.lower())
        if len(covered) != len(set(covered)):
            raise ConfigError("query.inventory_prompt_batches must not repeat phrases")
        missing = known - set(covered)
        if missing:
            raise ConfigError(
                "query.inventory_prompt_batches must cover inventory_vocabulary; missing: "
                + ", ".join(sorted(missing))
            )
    query = QueryConfig(
        max_queries_per_request=_positive_int(
            query_block["max_queries_per_request"], "query.max_queries_per_request"
        ),
        max_query_chars=_positive_int(query_block["max_query_chars"], "query.max_query_chars"),
        max_prompt_tokens=_positive_int(
            query_block["max_prompt_tokens"], "query.max_prompt_tokens"
        ),
        separator=str(query_block["separator"]),
        trailing_punctuation=str(query_block["trailing_punctuation"]),
        lowercase=bool(query_block["lowercase"]),
        drop_duplicate_queries=bool(query_block["drop_duplicate_queries"]),
        inventory_prompt_batches=tuple(inventory_prompt_batches),
    )
    if not query.separator:
        raise ConfigError("query.separator must be non-empty")
    categories = _parse_categories(block["categories"])

    det_block = block["detection"]
    _require(
        det_block,
        (
            "backend",
            "model_id",
            "revision",
            "cache_subdir",
            "license",
            "device",
            "precision",
            "box_threshold",
            "text_threshold",
            "category_box_thresholds",
            "max_queries_per_batch",
            "max_detections_per_batch",
            "min_bbox_area_px",
            "min_bbox_side_px",
            "border_margin_px",
            "max_clipped_area_fraction",
            "max_bbox_area_fraction",
        ),
        "perception.detection",
    )
    if det_block["backend"] != "transformers_grounding_dino":
        raise ConfigError("detection.backend must be transformers_grounding_dino")
    if det_block["model_id"] != "IDEA-Research/grounding-dino-tiny":
        raise ConfigError("detection.model_id must be IDEA-Research/grounding-dino-tiny")
    if len(str(det_block["revision"])) != 40:
        raise ConfigError("detection.revision must be a 40-character commit SHA")
    box_threshold = _finite(det_block["box_threshold"], "detection.box_threshold")
    text_threshold = _finite(det_block["text_threshold"], "detection.text_threshold")
    if not 0.0 <= box_threshold <= 1.0 or not 0.0 <= text_threshold <= 1.0:
        raise ConfigError("detection thresholds must be in [0, 1]")
    category_thresholds: dict[str, float] = {}
    for key, value in det_block["category_box_thresholds"].items():
        threshold = _finite(value, f"detection.category_box_thresholds.{key}")
        if not 0.0 <= threshold <= 1.0:
            raise ConfigError(f"detection.category_box_thresholds.{key} must be in [0, 1]")
        category_thresholds[str(key)] = threshold
    max_clipped = _finite(
        det_block["max_clipped_area_fraction"], "detection.max_clipped_area_fraction"
    )
    if not 0.0 < max_clipped <= 1.0:
        raise ConfigError("detection.max_clipped_area_fraction must be in (0, 1]")
    max_bbox_fraction = _finite(
        det_block["max_bbox_area_fraction"], "detection.max_bbox_area_fraction"
    )
    if not 0.0 < max_bbox_fraction <= 1.0:
        raise ConfigError("detection.max_bbox_area_fraction must be in (0, 1]")
    category_max_aspect: dict[str, float] = {}
    raw_aspect = det_block.get("category_max_aspect_ratio", {})
    if not isinstance(raw_aspect, dict):
        raise ConfigError("detection.category_max_aspect_ratio must be a mapping")
    for category, value in raw_aspect.items():
        ratio = _finite(value, f"detection.category_max_aspect_ratio.{category}")
        if ratio <= 0.0:
            raise ConfigError(f"detection.category_max_aspect_ratio.{category} must be positive")
        category_max_aspect[str(category)] = ratio
    detection = DetectionConfig(
        backend=str(det_block["backend"]),
        model_id=str(det_block["model_id"]),
        revision=str(det_block["revision"]),
        cache_subdir=str(det_block["cache_subdir"]),
        license=str(det_block["license"]),
        device=str(det_block["device"]),
        precision=str(det_block["precision"]),
        box_threshold=box_threshold,
        text_threshold=text_threshold,
        category_box_thresholds=category_thresholds,
        max_queries_per_batch=_positive_int(
            det_block["max_queries_per_batch"], "detection.max_queries_per_batch"
        ),
        max_detections_per_batch=_positive_int(
            det_block["max_detections_per_batch"], "detection.max_detections_per_batch"
        ),
        min_bbox_area_px=_finite(
            det_block["min_bbox_area_px"], "detection.min_bbox_area_px", minimum=0.0
        ),
        min_bbox_side_px=_finite(
            det_block["min_bbox_side_px"], "detection.min_bbox_side_px", minimum=0.0
        ),
        border_margin_px=_finite(
            det_block["border_margin_px"], "detection.border_margin_px", minimum=0.0
        ),
        max_clipped_area_fraction=max_clipped,
        max_bbox_area_fraction=max_bbox_fraction,
        category_max_aspect_ratio=category_max_aspect,
    )

    seg_block = block["segmentation"]
    _require(
        seg_block,
        (
            "backend",
            "model_id",
            "revision",
            "cache_subdir",
            "license",
            "device",
            "precision",
            "min_mask_area_px",
            "min_mask_quality",
            "min_mask_inside_box_fraction",
            "box_expansion_px",
            "max_mask_area_fraction",
            "max_boxes_per_prompt_batch",
            "keep_box_only_on_segmentation_failure",
        ),
        "perception.segmentation",
    )
    if seg_block["backend"] != "transformers_sam2":
        raise ConfigError("segmentation.backend must be transformers_sam2")
    if seg_block["model_id"] != "facebook/sam2.1-hiera-tiny":
        raise ConfigError("segmentation.model_id must be facebook/sam2.1-hiera-tiny")
    if len(str(seg_block["revision"])) != 40:
        raise ConfigError("segmentation.revision must be a 40-character commit SHA")
    min_quality = _finite(seg_block["min_mask_quality"], "segmentation.min_mask_quality")
    min_inside = _finite(
        seg_block["min_mask_inside_box_fraction"], "segmentation.min_mask_inside_box_fraction"
    )
    max_mask_fraction = _finite(
        seg_block["max_mask_area_fraction"], "segmentation.max_mask_area_fraction"
    )
    if not 0.0 <= min_quality <= 1.0 or not 0.0 <= min_inside <= 1.0:
        raise ConfigError("segmentation quality/fraction thresholds must be in [0, 1]")
    if not 0.0 < max_mask_fraction <= 1.0:
        raise ConfigError("segmentation.max_mask_area_fraction must be in (0, 1]")
    segmentation = SegmentationConfig(
        backend=str(seg_block["backend"]),
        model_id=str(seg_block["model_id"]),
        revision=str(seg_block["revision"]),
        cache_subdir=str(seg_block["cache_subdir"]),
        license=str(seg_block["license"]),
        device=str(seg_block["device"]),
        precision=str(seg_block["precision"]),
        min_mask_area_px=_positive_int(
            seg_block["min_mask_area_px"], "segmentation.min_mask_area_px"
        ),
        min_mask_quality=min_quality,
        min_mask_inside_box_fraction=min_inside,
        box_expansion_px=_finite(
            seg_block["box_expansion_px"], "segmentation.box_expansion_px", minimum=0.0
        ),
        max_mask_area_fraction=max_mask_fraction,
        max_boxes_per_prompt_batch=_positive_int(
            seg_block["max_boxes_per_prompt_batch"],
            "segmentation.max_boxes_per_prompt_batch",
        ),
        keep_box_only_on_segmentation_failure=bool(
            seg_block["keep_box_only_on_segmentation_failure"]
        ),
    )

    post = block["postprocessing"]
    _require(post, ("duplicate_suppression", "ambiguity"), "perception.postprocessing")
    dup_block = post["duplicate_suppression"]
    _require(
        dup_block,
        (
            "box_iou_threshold",
            "mask_iou_threshold",
            "same_synonym_group_only",
            "preserve_nested_containers",
            "nested_container_min_box_iou",
            "nested_max_area_ratio",
        ),
        "postprocessing.duplicate_suppression",
    )
    box_iou = _finite(dup_block["box_iou_threshold"], "duplicate_suppression.box_iou_threshold")
    mask_iou = _finite(dup_block["mask_iou_threshold"], "duplicate_suppression.mask_iou_threshold")
    if not 0.0 < box_iou <= 1.0 or not 0.0 < mask_iou <= 1.0:
        raise ConfigError("duplicate suppression IoU thresholds must be in (0, 1]")
    duplicates = DuplicateConfig(
        box_iou_threshold=box_iou,
        mask_iou_threshold=mask_iou,
        same_synonym_group_only=bool(dup_block["same_synonym_group_only"]),
        preserve_nested_containers=bool(dup_block["preserve_nested_containers"]),
        nested_container_min_box_iou=_finite(
            dup_block["nested_container_min_box_iou"],
            "duplicate_suppression.nested_container_min_box_iou",
            minimum=0.0,
        ),
        nested_max_area_ratio=_finite(
            dup_block["nested_max_area_ratio"],
            "duplicate_suppression.nested_max_area_ratio",
            minimum=0.0,
        ),
    )
    amb_block = post["ambiguity"]
    _require(
        amb_block,
        (
            "min_candidates",
            "min_candidate_confidence",
            "confidence_separation_threshold",
            "color_compatibility_required",
            "unknown_color_compatible",
            "require_multiple_categories_flag",
        ),
        "postprocessing.ambiguity",
    )
    sep = _finite(
        amb_block["confidence_separation_threshold"], "ambiguity.confidence_separation_threshold"
    )
    min_conf = _finite(amb_block["min_candidate_confidence"], "ambiguity.min_candidate_confidence")
    if not 0.0 <= min_conf <= 1.0 or not 0.0 <= sep <= 1.0:
        raise ConfigError("ambiguity thresholds must be in [0, 1]")
    ambiguity = AmbiguityConfig(
        min_candidates=_positive_int(
            amb_block["min_candidates"], "ambiguity.min_candidates", minimum=2
        ),
        min_candidate_confidence=min_conf,
        confidence_separation_threshold=sep,
        color_compatibility_required=bool(amb_block["color_compatibility_required"]),
        unknown_color_compatible=bool(amb_block["unknown_color_compatible"]),
        require_multiple_categories_flag=bool(amb_block["require_multiple_categories_flag"]),
    )
    color = _parse_color_config(block["color_classifier"])

    region_block = block["region_detector"]
    _require(
        region_block,
        (
            "enabled",
            "backend",
            "query_terms",
            "hue_bands_deg",
            "saturation_min",
            "value_min",
            "value_max",
            "min_area_px",
            "max_area_fraction",
            "min_rectangularity",
            "max_rectangularity",
            "min_solidity",
            "aspect_ratio_range",
            "morph_kernel",
            "max_edge_density",
            "border_margin_px",
            "confidence",
        ),
        "perception.region_detector",
    )
    hue_bands: dict[str, tuple[tuple[float, float], ...]] = {}
    if not isinstance(region_block["hue_bands_deg"], dict) or not region_block["hue_bands_deg"]:
        raise ConfigError("region_detector.hue_bands_deg must be a non-empty mapping")
    for name, ranges in region_block["hue_bands_deg"].items():
        parsed: list[tuple[float, float]] = []
        if not isinstance(ranges, list):
            raise ConfigError(f"region_detector.hue_bands_deg.{name} must be a list")
        for pair in ranges:
            if not isinstance(pair, list) or len(pair) != 2:
                raise ConfigError(f"region hue band for {name} must be [min, max]")
            low = _finite(pair[0], f"region.hue_bands_deg.{name}[0]")
            high = _finite(pair[1], f"region.hue_bands_deg.{name}[1]")
            if not 0.0 <= low < high <= 360.0:
                raise ConfigError(f"invalid region hue band for {name}: {pair}")
            parsed.append((low, high))
        hue_bands[str(name)] = tuple(parsed)
    aspect = region_block["aspect_ratio_range"]
    if not isinstance(aspect, list) or len(aspect) != 2:
        raise ConfigError("region_detector.aspect_ratio_range must be [min, max]")
    aspect_low = _finite(aspect[0], "region_detector.aspect_ratio_range[0]")
    aspect_high = _finite(aspect[1], "region_detector.aspect_ratio_range[1]")
    if aspect_low <= 0.0 or aspect_high <= aspect_low:
        raise ConfigError("region_detector.aspect_ratio_range is invalid")
    region_conf = _finite(region_block["confidence"], "region_detector.confidence")
    if not 0.0 <= region_conf <= 1.0:
        raise ConfigError("region_detector.confidence must be in [0, 1]")
    min_rect = _finite(region_block["min_rectangularity"], "region_detector.min_rectangularity")
    max_rect = _finite(region_block["max_rectangularity"], "region_detector.max_rectangularity")
    if not 0.0 <= min_rect < max_rect <= 1.0:
        raise ConfigError("region_detector rectangularity bounds are invalid")
    region = RegionConfig(
        enabled=bool(region_block["enabled"]),
        backend=str(region_block["backend"]),
        query_terms=tuple(
            str(v).lower()
            for v in _string_list(region_block["query_terms"], "region_detector.query_terms")
        ),
        hue_bands_deg=hue_bands,
        saturation_min=_finite(region_block["saturation_min"], "region_detector.saturation_min"),
        value_min=_finite(region_block["value_min"], "region_detector.value_min"),
        value_max=_finite(region_block["value_max"], "region_detector.value_max"),
        min_area_px=_positive_int(region_block["min_area_px"], "region_detector.min_area_px"),
        max_area_fraction=_finite(
            region_block["max_area_fraction"], "region_detector.max_area_fraction"
        ),
        min_rectangularity=min_rect,
        max_rectangularity=max_rect,
        min_solidity=_finite(region_block["min_solidity"], "region_detector.min_solidity"),
        aspect_ratio_range=(aspect_low, aspect_high),
        morph_kernel=_positive_int(region_block["morph_kernel"], "region_detector.morph_kernel"),
        max_edge_density=_finite(
            region_block["max_edge_density"], "region_detector.max_edge_density"
        ),
        border_margin_px=_finite(
            region_block["border_margin_px"], "region_detector.border_margin_px", minimum=0.0
        ),
        confidence=region_conf,
    )

    rgbd_block = block["rgbd"]
    _require(
        rgbd_block,
        (
            "color_topic",
            "depth_topic",
            "color_info_topic",
            "depth_info_topic",
            "clock_topic",
            "diagnostics_topic",
            "color_encoding",
            "depth_encoding",
            "depth_units",
            "depth_aligned_with_color",
            "optical_frame",
            "invalid_depth_handling",
            "optional_noise_model",
            "buffer_size",
            "max_observation_age_sim_s",
            "max_observation_age_wall_s",
            "fresh_for_manipulation_max_age_sim_s",
            "observation_wait_timeout_s",
            "require_depth_for_bundle",
        ),
        "perception.rgbd",
    )
    if rgbd_block["color_encoding"] != "rgb8":
        raise ConfigError("rgbd.color_encoding must be rgb8")
    if rgbd_block["depth_encoding"] != "32FC1" or rgbd_block["depth_units"] != "meters":
        raise ConfigError("rgbd depth must be 32FC1 in meters")
    if rgbd_block["depth_aligned_with_color"] is not True:
        raise ConfigError("rgbd.depth_aligned_with_color must be true")
    rgbd = RgbdConfig(
        color_topic=str(rgbd_block["color_topic"]),
        depth_topic=str(rgbd_block["depth_topic"]),
        color_info_topic=str(rgbd_block["color_info_topic"]),
        depth_info_topic=str(rgbd_block["depth_info_topic"]),
        clock_topic=str(rgbd_block["clock_topic"]),
        diagnostics_topic=str(rgbd_block["diagnostics_topic"]),
        color_encoding=str(rgbd_block["color_encoding"]),
        depth_encoding=str(rgbd_block["depth_encoding"]),
        depth_units=str(rgbd_block["depth_units"]),
        depth_aligned_with_color=bool(rgbd_block["depth_aligned_with_color"]),
        optical_frame=str(rgbd_block["optical_frame"]),
        invalid_depth_handling=str(rgbd_block["invalid_depth_handling"]),
        optional_noise_model=str(rgbd_block["optional_noise_model"]),
        buffer_size=_positive_int(rgbd_block["buffer_size"], "rgbd.buffer_size"),
        max_observation_age_sim_s=_finite(
            rgbd_block["max_observation_age_sim_s"],
            "rgbd.max_observation_age_sim_s",
            minimum=0.0,
        ),
        max_observation_age_wall_s=_finite(
            rgbd_block["max_observation_age_wall_s"],
            "rgbd.max_observation_age_wall_s",
            minimum=0.0,
        ),
        fresh_for_manipulation_max_age_sim_s=_finite(
            rgbd_block["fresh_for_manipulation_max_age_sim_s"],
            "rgbd.fresh_for_manipulation_max_age_sim_s",
            minimum=0.0,
        ),
        observation_wait_timeout_s=_finite(
            rgbd_block["observation_wait_timeout_s"],
            "rgbd.observation_wait_timeout_s",
            minimum=0.0,
        ),
        require_depth_for_bundle=bool(rgbd_block["require_depth_for_bundle"]),
    )

    models_block = block["models"]
    _require(
        models_block,
        ("root_env", "default_model_root", "local_files_only", "trust_remote_code"),
        "perception.models",
    )
    if bool(models_block["trust_remote_code"]):
        raise ConfigError("perception.models.trust_remote_code must remain false")
    models = ModelConfig(
        root_env=str(models_block["root_env"]),
        default_model_root=str(models_block["default_model_root"]),
        local_files_only=bool(models_block["local_files_only"]),
        trust_remote_code=bool(models_block["trust_remote_code"]),
    )

    profiles_block = block["profiles"]
    _require(profiles_block, ("default", "verified", "unverified"), "perception.profiles")
    verified = tuple(str(v) for v in _string_list(profiles_block["verified"], "profiles.verified"))
    unverified = tuple(
        str(v) for v in _string_list(profiles_block["unverified"], "profiles.unverified")
    )
    default_profile = str(profiles_block["default"])
    if default_profile not in verified:
        raise ConfigError("perception.profiles.default must be a verified profile")
    if set(verified) & set(unverified):
        raise ConfigError("verified and unverified profiles must be disjoint")

    worker_block = block["worker"]
    _require(
        worker_block,
        (
            "mode",
            "startup_timeout_s",
            "default_timeout_s",
            "max_timeout_s",
            "cancel_terminate_grace_s",
            "shutdown_timeout_s",
            "cpu_threads",
            "reject_when_busy",
            "max_pending_requests",
            "max_restarts_per_request",
        ),
        "perception.worker",
    )
    if worker_block["mode"] not in ("process", "thread", "inprocess"):
        raise ConfigError("worker.mode must be process, thread, or inprocess")
    worker = WorkerConfig(
        mode=str(worker_block["mode"]),
        startup_timeout_s=_finite(
            worker_block["startup_timeout_s"], "worker.startup_timeout_s", minimum=0.1
        ),
        default_timeout_s=_finite(
            worker_block["default_timeout_s"], "worker.default_timeout_s", minimum=0.1
        ),
        max_timeout_s=_finite(worker_block["max_timeout_s"], "worker.max_timeout_s", minimum=1.0),
        cancel_terminate_grace_s=_finite(
            worker_block["cancel_terminate_grace_s"],
            "worker.cancel_terminate_grace_s",
            minimum=0.0,
        ),
        shutdown_timeout_s=_finite(
            worker_block["shutdown_timeout_s"], "worker.shutdown_timeout_s", minimum=0.1
        ),
        cpu_threads=_positive_int(worker_block["cpu_threads"], "worker.cpu_threads"),
        reject_when_busy=bool(worker_block["reject_when_busy"]),
        max_pending_requests=_positive_int(
            worker_block["max_pending_requests"], "worker.max_pending_requests", minimum=0
        ),
        max_restarts_per_request=_positive_int(
            worker_block["max_restarts_per_request"],
            "worker.max_restarts_per_request",
            minimum=0,
        ),
    )
    if worker.default_timeout_s > worker.max_timeout_s:
        raise ConfigError("worker.default_timeout_s must not exceed max_timeout_s")
    debug_block = block["debug_image"]
    _require(
        debug_block,
        ("topic", "enabled_default", "box_thickness", "mask_alpha"),
        "perception.debug_image",
    )
    alpha = _finite(debug_block["mask_alpha"], "debug_image.mask_alpha")
    if not 0.0 <= alpha <= 1.0:
        raise ConfigError("debug_image.mask_alpha must be in [0, 1]")
    debug = DebugImageConfig(
        topic=str(debug_block["topic"]),
        enabled_default=bool(debug_block["enabled_default"]),
        box_thickness=_positive_int(debug_block["box_thickness"], "debug_image.box_thickness"),
        mask_alpha=alpha,
    )
    outputs = {str(k): str(v) for k, v in block["outputs"].items()}
    _require(outputs, ("detect_action", "debug_image_topic"), "perception.outputs")
    config_hash = _configuration_hash(path, data)
    return PerceptionConfig(
        schema_version=int(block["schema_version"]),
        event_driven=True,
        stages=stages,
        inventory_vocabulary=inventory,
        query=query,
        categories=categories,
        detection=detection,
        segmentation=segmentation,
        duplicates=duplicates,
        ambiguity=ambiguity,
        color=color,
        region=region,
        rgbd=rgbd,
        models=models,
        default_profile=default_profile,
        verified_profiles=verified,
        unverified_profiles=unverified,
        worker=worker,
        debug_image=debug,
        outputs=outputs,
        config_path=str(path),
        config_hash=config_hash,
    )


def _configuration_hash(path: Path, data: dict[str, Any]) -> str:
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    digest = hashlib.sha256()
    digest.update(path.name.encode("utf-8"))
    digest.update(b"\0")
    digest.update(canonical.encode("utf-8"))
    return digest.hexdigest()


def load_profile(config: PerceptionConfig, profile_name: str | None = None) -> ProfileConfig:
    name = profile_name or config.default_profile
    cfg_dir = Path(config.config_path).parent
    profile_path = cfg_dir / "profiles" / f"{name}.yaml"
    data = _load_yaml(profile_path)
    _require(
        data,
        (
            "profile",
            "description",
            "torch_device",
            "allow_gpu",
            "max_gpu_models_resident",
            "sequential_model_residency",
            "release_models_after_inference",
            "requires_measured_capacity",
            "resource_safety",
            "perception",
        ),
        "resource profile",
    )
    if str(data["profile"]) != name:
        raise ConfigError(f"profile name {data['profile']!r} does not match requested {name!r}")
    if not isinstance(data["allow_gpu"], bool):
        raise ConfigError("profile.allow_gpu must be a boolean")
    if data["torch_device"] not in ("cpu", "cuda"):
        raise ConfigError("profile.torch_device must be cpu or cuda")
    if data["allow_gpu"] != (data["torch_device"] == "cuda"):
        raise ConfigError("profile.allow_gpu and torch_device are inconsistent")
    perception_block = data["perception"]
    if not isinstance(perception_block, dict):
        raise ConfigError("profile.perception must be a mapping")
    _require(
        perception_block,
        ("device", "precision", "cpu_threads", "verified"),
        "profile.perception",
    )
    if bool(perception_block["verified"]) != (name in config.verified_profiles):
        raise ConfigError(
            f"profile.perception.verified does not match verified profile list for {name!r}"
        )
    if perception_block["device"] != data["torch_device"]:
        raise ConfigError("profile.perception.device must match profile.torch_device")
    return ProfileConfig(
        profile=name,
        torch_device=str(data["torch_device"]),
        allow_gpu=bool(data["allow_gpu"]),
        max_gpu_models_resident=int(data["max_gpu_models_resident"]),
        sequential_model_residency=bool(data["sequential_model_residency"]),
        release_models_after_inference=bool(data["release_models_after_inference"]),
        requires_measured_capacity=bool(data["requires_measured_capacity"]),
        perception=dict(perception_block),
        resource_safety=dict(data["resource_safety"]),
        raw=dict(data),
    )


def resolve_model_root(config: PerceptionConfig, config_dir: Path | str | None = None) -> Path:
    env_root = os.environ.get(config.models.root_env) or os.environ.get("HF_HOME")
    if env_root:
        base = Path(env_root)
        # HF_HOME points at .../huggingface; EMBODIED_MODEL_DIR points at models/.
        if base.name.lower() == "huggingface" and (base / "grounding-dino-tiny").exists():
            return base.resolve()
        if (base / "huggingface").is_dir():
            return (base / "huggingface").resolve()
        return base.resolve()
    cfg_dir = Path(config_dir) if config_dir is not None else Path(config.config_path).parent
    candidates = [
        cfg_dir.parent / config.models.default_model_root,
        Path(config.models.default_model_root),
        cfg_dir / config.models.default_model_root,
    ]
    try:
        candidates.append(find_project_root() / config.models.default_model_root)
    except ConfigError:
        pass
    for candidate in candidates:
        if candidate.is_dir():
            return candidate.resolve()
    return candidates[0].resolve()
