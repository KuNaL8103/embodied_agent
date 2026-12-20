"""Unit tests for perception configuration and pinned model registry validation."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from embodied_perception.configuration import (
    load_perception_config,
    load_profile,
    resolve_model_root,
)
from embodied_perception.model_registry import ModelRegistry
from embodied_perception.resource_manager import ResourceManager
from embodied_perception.types import PerceptionError

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "config"

pytestmark = pytest.mark.unit


def _write_fake_snapshots(root: Path, config, *, revision_override: str | None = None) -> None:
    manifest = {"models": []}
    for role, spec, model_type, architectures in (
        (
            "detector",
            config.detection,
            "grounding-dino",
            ["GroundingDinoForObjectDetection"],
        ),
        ("segmenter", config.segmentation, "sam2_video", ["Sam2VideoModel"]),
    ):
        directory = root / spec.cache_subdir
        directory.mkdir(parents=True, exist_ok=True)
        config_payload = {
            "model_type": model_type,
            "architectures": architectures,
            "max_text_len": 256,
        }
        (directory / "config.json").write_text(json.dumps(config_payload), encoding="utf-8")
        required = (
            (
                "preprocessor_config.json",
                "model.safetensors",
                "tokenizer.json",
                "tokenizer_config.json",
                "vocab.txt",
            )
            if role == "detector"
            else ("preprocessor_config.json", "processor_config.json", "model.safetensors")
        )
        for name in required:
            (directory / name).write_text("test", encoding="utf-8")
        manifest["models"].append(
            {
                "name": spec.cache_subdir,
                "repo_id": spec.model_id,
                "revision": revision_override
                if revision_override and role == "detector"
                else spec.revision,
                "local_dir": spec.cache_subdir,
            }
        )
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_load_perception_config_validates_and_hashes():
    config = load_perception_config(CONFIG_DIR)
    assert config.event_driven is True
    assert config.config_hash and len(config.config_hash) == 64
    assert len(config.inventory_vocabulary) == 17
    assert config.detection.max_bbox_area_fraction == pytest.approx(0.20)
    assert config.detection.category_max_aspect_ratio["cylinder"] == pytest.approx(0.74)
    assert config.duplicates.nested_max_area_ratio == pytest.approx(0.80)
    assert "green" in config.region.hue_bands_deg
    assert config.color.palette["blue"] == (42, 76, 216)
    assert config.rgbd.color_topic == "/camera/color/image_raw"


def test_resource_profiles_verified_and_unverified_contract():
    config = load_perception_config(CONFIG_DIR)
    cpu = load_profile(config, "cpu_only")
    assert cpu.profile == "cpu_only"
    assert cpu.perception["verified"] is True
    assert cpu.perception["device"] == "cpu"
    assert cpu.perception["cpu_threads"] == 2
    split = load_profile(config, "gpu_split")
    assert split.perception["verified"] is False
    assert split.perception["sequential_model_residency"] is True
    full = load_profile(config, "gpu_full")
    assert full.perception["verified"] is False

    class DummyRegistry:
        pass

    with pytest.raises(PerceptionError) as exc:
        ResourceManager(config, DummyRegistry(), profile_name="gpu_split")  # type: ignore[arg-type]
    assert exc.value.code == "UNVERIFIED_RESOURCE_PROFILE"
    with pytest.raises(PerceptionError) as exc:
        ResourceManager(config, DummyRegistry(), profile_name="gpu_full")  # type: ignore[arg-type]
    assert exc.value.code == "UNVERIFIED_RESOURCE_PROFILE"
    manager = ResourceManager(config, DummyRegistry(), profile_name="cpu_only")  # type: ignore[arg-type]
    assert manager.profile.profile == "cpu_only"


def test_config_rejects_invalid_inventory_batch_coverage(tmp_path):
    config_dir = tmp_path / "config"
    shutil.copytree(CONFIG_DIR, config_dir)
    text = (config_dir / "perception.yaml").read_text(encoding="utf-8")
    text = text.replace("      - [marked region]\n", "")
    (config_dir / "perception.yaml").write_text(text, encoding="utf-8")
    with pytest.raises(Exception) as exc:
        load_perception_config(config_dir)
    assert "must cover inventory_vocabulary" in str(exc.value)


def test_model_registry_verifies_pinned_manifest_and_files(tmp_path):
    config = load_perception_config(CONFIG_DIR)
    root = tmp_path / "models"
    _write_fake_snapshots(root, config)
    registry = ModelRegistry(config, model_root=root)
    metadata = registry.base_metadata()
    assert metadata["local_files_only"] is True
    assert metadata["trust_remote_code"] is False
    assert metadata["detector"]["revision"] == config.detection.revision
    assert metadata["detector"]["manifest_verified"] is True
    assert metadata["segmenter"]["revision"] == config.segmentation.revision
    assert "Sam2VideoModel" in metadata["segmenter"]["compatibility_note"]
    assert resolve_model_root(config, CONFIG_DIR).name in ("huggingface", "models")


def test_model_registry_rejects_revision_mismatch_missing_manifest_and_files(tmp_path):
    config = load_perception_config(CONFIG_DIR)
    root = tmp_path / "models"
    _write_fake_snapshots(root, config, revision_override="0" * 40)
    with pytest.raises(PerceptionError) as exc:
        ModelRegistry(config, model_root=root)
    assert exc.value.code == "MODEL_REVISION_MISMATCH"

    root2 = tmp_path / "models2"
    _write_fake_snapshots(root2, config)
    (root2 / "manifest.json").unlink()
    with pytest.raises(PerceptionError) as exc:
        ModelRegistry(config, model_root=root2)
    assert exc.value.code == "MODEL_REVISION_UNVERIFIED"

    root3 = tmp_path / "models3"
    _write_fake_snapshots(root3, config)
    (root3 / config.detection.cache_subdir / "model.safetensors").unlink()
    with pytest.raises(PerceptionError) as exc:
        ModelRegistry(config, model_root=root3)
    assert exc.value.code == "MODEL_UNAVAILABLE"

    root4 = tmp_path / "models4"
    _write_fake_snapshots(root4, config)
    config_path = root4 / config.detection.cache_subdir / "config.json"
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    payload["architectures"] = ["SomethingElse"]
    config_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(PerceptionError) as exc:
        ModelRegistry(config, model_root=root4)
    assert exc.value.code == "INCOMPATIBLE_MODEL_API"

    missing_root = tmp_path / "absent"
    with pytest.raises(PerceptionError) as exc:
        ModelRegistry(config, model_root=missing_root)
    assert exc.value.code == "MODEL_UNAVAILABLE"


def test_model_registry_token_limit_must_fit_model_limit(tmp_path):
    config = load_perception_config(CONFIG_DIR)
    root = tmp_path / "models"
    _write_fake_snapshots(root, config)
    payload_path = root / config.detection.cache_subdir / "config.json"
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    payload["max_text_len"] = 64
    payload_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(PerceptionError) as exc:
        ModelRegistry(config, model_root=root)
    assert exc.value.code == "INVALID_CONFIGURATION"
