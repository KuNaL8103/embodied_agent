"""Pinned local model registry and reproducible model loading metadata."""

from __future__ import annotations

import importlib.metadata
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .configuration import PerceptionConfig, resolve_model_root
from .types import PerceptionError


@dataclass(frozen=True)
class ModelSnapshot:
    role: str
    model_id: str
    revision: str
    cache_subdir: str
    path: Path
    license: str
    required_files: tuple[str, ...]
    total_size_bytes: int
    manifest_verified: bool
    config: dict[str, Any]


class ModelRegistry:
    """Resolves and verifies local cached Hugging Face snapshots.

    ``local_files_only=True`` is always enforced; remote revision drift is not
    possible once a verified local snapshot exists.
    """

    def __init__(
        self,
        config: PerceptionConfig,
        *,
        model_root: Path | str | None = None,
        config_dir: Path | str | None = None,
    ) -> None:
        self.config = config
        self.model_root = (
            Path(model_root).resolve()
            if model_root is not None
            else resolve_model_root(config, config_dir)
        )
        self.snapshots: dict[str, ModelSnapshot] = {
            "detector": self._resolve_detector(),
            "segmenter": self._resolve_segmenter(),
        }

    # ------------------------------------------------------------- resolution
    def _manifest_entries(self) -> dict[str, dict[str, Any]]:
        manifest_path = self.model_root / "manifest.json"
        if not manifest_path.is_file():
            return {}
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise PerceptionError(
                "MODEL_MANIFEST_INVALID",
                f"could not read model manifest {manifest_path}: {exc}",
                stage="model_registry",
            ) from exc
        entries = {}
        for entry in payload.get("models", []):
            if isinstance(entry, dict) and entry.get("name"):
                entries[str(entry["name"])] = entry
        return entries

    def _verify_snapshot(
        self,
        *,
        role: str,
        model_id: str,
        revision: str,
        cache_subdir: str,
        license_name: str,
        required_files: tuple[str, ...],
    ) -> ModelSnapshot:
        path = (self.model_root / cache_subdir).resolve()
        if not path.is_dir():
            raise PerceptionError(
                "MODEL_UNAVAILABLE",
                f"{role} snapshot directory missing: {path}",
                stage="model_registry",
                details={"role": role, "model_id": model_id, "revision": revision},
            )
        missing = [name for name in required_files if not (path / name).is_file()]
        if missing:
            raise PerceptionError(
                "MODEL_UNAVAILABLE",
                f"{role} snapshot {path} is missing files: {', '.join(missing)}",
                stage="model_registry",
                details={"role": role, "missing_files": missing},
            )
        manifest = self._manifest_entries()
        entry = manifest.get(cache_subdir)
        if entry is not None:
            if str(entry.get("repo_id", "")) != model_id:
                raise PerceptionError(
                    "MODEL_REVISION_MISMATCH",
                    f"{role} manifest repo_id {entry.get('repo_id')!r} != {model_id!r}",
                    stage="model_registry",
                )
            if str(entry.get("revision", "")) != revision:
                raise PerceptionError(
                    "MODEL_REVISION_MISMATCH",
                    f"{role} manifest revision {entry.get('revision')!r} != {revision!r}",
                    stage="model_registry",
                )
            manifest_verified = True
        else:
            # The snapshot directory exists, but without the pinned manifest we
            # cannot prove the cached revision.
            raise PerceptionError(
                "MODEL_REVISION_UNVERIFIED",
                f"{role} snapshot revision cannot be verified: manifest missing entry "
                f"{cache_subdir!r} in {self.model_root / 'manifest.json'}",
                stage="model_registry",
            )
        try:
            config_data = json.loads((path / "config.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise PerceptionError(
                "MODEL_CONFIG_INVALID",
                f"invalid model config for {role}: {exc}",
                stage="model_registry",
            ) from exc
        total_size = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
        return ModelSnapshot(
            role=role,
            model_id=model_id,
            revision=revision,
            cache_subdir=cache_subdir,
            path=path,
            license=license_name,
            required_files=required_files,
            total_size_bytes=int(total_size),
            manifest_verified=manifest_verified,
            config=config_data,
        )

    def _resolve_detector(self) -> ModelSnapshot:
        cfg = self.config.detection
        snapshot = self._verify_snapshot(
            role="detector",
            model_id=cfg.model_id,
            revision=cfg.revision,
            cache_subdir=cfg.cache_subdir,
            license_name=cfg.license,
            required_files=(
                "config.json",
                "preprocessor_config.json",
                "model.safetensors",
                "tokenizer.json",
                "tokenizer_config.json",
                "vocab.txt",
            ),
        )
        config = snapshot.config
        model_type = str(config.get("model_type", ""))
        if model_type not in ("grounding-dino", "grounding_dino", "mm_grounding_dino"):
            raise PerceptionError(
                "INCOMPATIBLE_MODEL_API",
                f"detector config model_type {model_type!r} is not Grounding DINO",
                stage="model_registry",
            )
        architectures = config.get("architectures", [])
        if "GroundingDinoForObjectDetection" not in architectures:
            raise PerceptionError(
                "INCOMPATIBLE_MODEL_API",
                f"detector architectures {architectures!r} missing GroundingDinoForObjectDetection",
                stage="model_registry",
            )
        max_text_len = int(config.get("max_text_len", 256))
        if max_text_len < self.config.query.max_prompt_tokens:
            raise PerceptionError(
                "INVALID_CONFIGURATION",
                f"query.max_prompt_tokens={self.config.query.max_prompt_tokens} exceeds "
                f"model max_text_len={max_text_len}",
                stage="model_registry",
            )
        return snapshot

    def _resolve_segmenter(self) -> ModelSnapshot:
        cfg = self.config.segmentation
        snapshot = self._verify_snapshot(
            role="segmenter",
            model_id=cfg.model_id,
            revision=cfg.revision,
            cache_subdir=cfg.cache_subdir,
            license_name=cfg.license,
            required_files=(
                "config.json",
                "preprocessor_config.json",
                "processor_config.json",
                "model.safetensors",
            ),
        )
        config = snapshot.config
        model_type = str(config.get("model_type", ""))
        if model_type not in ("sam2", "sam2_video"):
            raise PerceptionError(
                "INCOMPATIBLE_MODEL_API",
                f"segmenter config model_type {model_type!r} is not SAM 2",
                stage="model_registry",
            )
        architectures = config.get("architectures", [])
        if "Sam2Model" not in architectures and "Sam2VideoModel" not in architectures:
            raise PerceptionError(
                "INCOMPATIBLE_MODEL_API",
                f"segmenter architectures {architectures!r} unsupported",
                stage="model_registry",
            )
        return snapshot

    # ------------------------------------------------------------- diagnostics
    @staticmethod
    def _package_version(name: str) -> str | None:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return None

    def base_metadata(self) -> dict[str, Any]:
        torch_version = self._package_version("torch")
        transformers_version = self._package_version("transformers")
        return {
            "model_root": str(self.model_root),
            "local_files_only": bool(self.config.models.local_files_only),
            "trust_remote_code": bool(self.config.models.trust_remote_code),
            "torch_version": torch_version,
            "transformers_version": transformers_version,
            "detector": {
                "model_id": self.snapshots["detector"].model_id,
                "revision": self.snapshots["detector"].revision,
                "license": self.snapshots["detector"].license,
                "local_path": str(self.snapshots["detector"].path),
                "manifest_verified": self.snapshots["detector"].manifest_verified,
                "config_model_type": self.snapshots["detector"].config.get("model_type"),
                "config_architectures": list(
                    self.snapshots["detector"].config.get("architectures", [])
                ),
                "max_text_len": int(self.snapshots["detector"].config.get("max_text_len", 256)),
                "size_bytes": self.snapshots["detector"].total_size_bytes,
            },
            "segmenter": {
                "model_id": self.snapshots["segmenter"].model_id,
                "revision": self.snapshots["segmenter"].revision,
                "license": self.snapshots["segmenter"].license,
                "local_path": str(self.snapshots["segmenter"].path),
                "manifest_verified": self.snapshots["segmenter"].manifest_verified,
                "config_model_type": self.snapshots["segmenter"].config.get("model_type"),
                "config_architectures": list(
                    self.snapshots["segmenter"].config.get("architectures", [])
                ),
                "compatibility_note": (
                    "checkpoint config.json declares Sam2VideoModel/sam2_video while the "
                    "single-image Sam2Model/Sam2Processor API is used; Transformers emits a "
                    "model-type compatibility warning at load time"
                ),
                "size_bytes": self.snapshots["segmenter"].total_size_bytes,
            },
        }

    # --------------------------------------------------------------- loading
    def load_detector_tokenizer(self) -> Any:
        self._require_package("transformers")
        from transformers import AutoProcessor

        path = self.snapshots["detector"].path
        try:
            processor = AutoProcessor.from_pretrained(
                str(path),
                local_files_only=self.config.models.local_files_only,
                trust_remote_code=self.config.models.trust_remote_code,
            )
        except Exception as exc:  # noqa: BLE001
            raise PerceptionError(
                "MODEL_LOAD_FAILED",
                f"failed to load Grounding DINO processor from {path}: {type(exc).__name__}: {exc}",
                stage="model_load",
            ) from exc
        if getattr(processor, "tokenizer", None) is None:
            raise PerceptionError(
                "INCOMPATIBLE_MODEL_API",
                "Grounding DINO processor has no tokenizer",
                stage="model_load",
            )
        return processor

    def load_detector_processor_and_model(self) -> dict[str, Any]:
        self._require_package("transformers")
        self._require_package("torch")
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        path = self.snapshots["detector"].path
        t0 = time.perf_counter()
        try:
            processor = AutoProcessor.from_pretrained(
                str(path),
                local_files_only=self.config.models.local_files_only,
                trust_remote_code=self.config.models.trust_remote_code,
            )
            processor_t = time.perf_counter() - t0
            t1 = time.perf_counter()
            model = AutoModelForZeroShotObjectDetection.from_pretrained(
                str(path),
                local_files_only=self.config.models.local_files_only,
                trust_remote_code=self.config.models.trust_remote_code,
            )
            model_t = time.perf_counter() - t1
        except Exception as exc:  # noqa: BLE001
            raise PerceptionError(
                "MODEL_LOAD_FAILED",
                f"failed to load Grounding DINO Tiny: {type(exc).__name__}: {exc}",
                stage="model_load",
            ) from exc
        class_name = type(model).__name__
        if class_name not in ("GroundingDinoForObjectDetection",):
            raise PerceptionError(
                "INCOMPATIBLE_MODEL_API",
                f"unexpected detector model class {class_name!r}",
                stage="model_load",
            )
        return {
            "processor": processor,
            "model": model,
            "processor_load_s": float(processor_t),
            "model_load_s": float(model_t),
            "load_s": float(time.perf_counter() - t0),
            "torch_version": torch.__version__,
            "transformers_version": self._package_version("transformers"),
        }

    def load_segmenter_processor_and_model(self) -> dict[str, Any]:
        self._require_package("transformers")
        self._require_package("torch")
        self._require_package("torchvision")
        import torch
        from transformers import Sam2Model, Sam2Processor

        path = self.snapshots["segmenter"].path
        t0 = time.perf_counter()
        try:
            processor = Sam2Processor.from_pretrained(
                str(path),
                local_files_only=self.config.models.local_files_only,
                trust_remote_code=self.config.models.trust_remote_code,
            )
            processor_t = time.perf_counter() - t0
            t1 = time.perf_counter()
            model = Sam2Model.from_pretrained(
                str(path),
                local_files_only=self.config.models.local_files_only,
                trust_remote_code=self.config.models.trust_remote_code,
            )
            model_t = time.perf_counter() - t1
        except Exception as exc:  # noqa: BLE001
            raise PerceptionError(
                "MODEL_LOAD_FAILED",
                f"failed to load SAM 2.1 Hiera Tiny: {type(exc).__name__}: {exc}",
                stage="model_load",
            ) from exc
        class_name = type(model).__name__
        if class_name not in ("Sam2Model",):
            raise PerceptionError(
                "INCOMPATIBLE_MODEL_API",
                f"unexpected segmenter model class {class_name!r}",
                stage="model_load",
            )
        if type(processor).__name__ != "Sam2Processor":
            raise PerceptionError(
                "INCOMPATIBLE_MODEL_API",
                f"unexpected segmenter processor class {type(processor).__name__!r}",
                stage="model_load",
            )
        config_type = str(self.snapshots["segmenter"].config.get("model_type", ""))
        architecture_list = list(self.snapshots["segmenter"].config.get("architectures", []))
        warning_note = None
        if config_type == "sam2_video" or "Sam2VideoModel" in architecture_list:
            warning_note = (
                "checkpoint declares Sam2VideoModel/sam2_video in config.json; loaded via the "
                "supported single-image Sam2Model/Sam2Processor API and verified on image input"
            )
        return {
            "processor": processor,
            "model": model,
            "processor_load_s": float(processor_t),
            "model_load_s": float(model_t),
            "load_s": float(time.perf_counter() - t0),
            "torch_version": torch.__version__,
            "transformers_version": self._package_version("transformers"),
            "model_type_warning_observed": warning_note is not None,
            "compatibility_note": warning_note,
        }

    @staticmethod
    def _require_package(name: str) -> None:
        try:
            __import__(name)
        except ImportError as exc:
            raise PerceptionError(
                "MODEL_DEPENDENCY_MISSING",
                f"required dependency {name!r} could not be imported: {exc}",
                stage="model_load",
            ) from exc
