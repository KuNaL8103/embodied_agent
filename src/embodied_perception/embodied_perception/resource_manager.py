"""Device selection, model residency, and resource release for perception."""

from __future__ import annotations

import gc
import os
import threading
import time
from dataclasses import dataclass
from typing import Any

from .configuration import PerceptionConfig, ProfileConfig, load_profile
from .model_registry import ModelRegistry
from .types import PerceptionError


@dataclass(frozen=True)
class DeviceInfo:
    profile: str
    device: str
    precision: str
    verified: bool
    torch_device: str
    allow_gpu: bool
    cuda_available: bool
    cpu_threads: int
    torch_num_threads: int
    cpu_affinity: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "device": self.device,
            "precision": self.precision,
            "verified": bool(self.verified),
            "torch_device": self.torch_device,
            "allow_gpu": self.allow_gpu,
            "cuda_available": bool(self.cuda_available),
            "cpu_threads": int(self.cpu_threads),
            "torch_num_threads": int(self.torch_num_threads),
            "cpu_affinity": [int(v) for v in self.cpu_affinity],
        }


class ResourceManager:
    """Single bounded owner of loaded perception models.

    CPU-only is the verified profile. ``gpu_split`` and ``gpu_full`` remain
    explicitly unverified configuration profiles and are rejected at runtime
    until measured hardware capacity is validated.
    """

    def __init__(
        self,
        config: PerceptionConfig,
        registry: ModelRegistry,
        *,
        profile_name: str | None = None,
        config_dir: Any = None,
    ) -> None:
        self.config = config
        self.registry = registry
        name = profile_name or config.default_profile
        self.profile: ProfileConfig = load_profile(config, name)
        if self.profile.profile not in config.verified_profiles:
            raise PerceptionError(
                "UNVERIFIED_RESOURCE_PROFILE",
                f"resource profile {self.profile.profile!r} is configured but not verified; "
                f"verified profiles: {', '.join(config.verified_profiles)}",
                stage="resource_profile",
                details={"profile": self.profile.profile},
            )
        if (
            self.profile.profile == "cpu_only"
            and str(self.profile.perception.get("device", self.profile.torch_device)) != "cpu"
        ):
            raise PerceptionError(
                "INVALID_CONFIGURATION",
                "cpu_only profile must select CPU device",
                stage="resource_profile",
            )
        self._config_dir = config_dir
        self._lock = threading.RLock()
        self._detector: dict[str, Any] | None = None
        self._segmenter: dict[str, Any] | None = None
        self._load_count = {"detector": 0, "segmenter": 0}
        self._release_count = {"detector": 0, "segmenter": 0}
        self._last_load_s = {"detector": None, "segmenter": None}
        self._started = False
        self._closed = False

    # --------------------------------------------------------------- device
    def configure_runtime(self) -> DeviceInfo:
        import torch

        with self._lock:
            cpu_threads = int(
                self.profile.perception.get("cpu_threads", self.config.worker.cpu_threads)
            )
            available = os.cpu_count() or 1
            threads = max(1, min(cpu_threads, available))
            torch.set_num_threads(threads)
            if not self._started:
                # Keep inter-op parallelism at one worker thread so inference
                # cannot oversubscribe the simulation/control/safety cores.
                try:
                    import torch as _torch

                    _torch.set_num_interop_threads(1)
                except Exception:  # noqa: BLE001
                    pass
            torch.set_grad_enabled(False)
            if not self._started:
                self._started = True
            cuda_available = bool(torch.cuda.is_available())
            device = str(self.profile.perception.get("device", self.profile.torch_device))
            precision = str(self.profile.perception.get("precision", "float32"))
            try:
                affinity = tuple(sorted(int(v) for v in os.sched_getaffinity(0)))
            except Exception:  # noqa: BLE001
                affinity = ()
            return DeviceInfo(
                profile=self.profile.profile,
                device=device,
                precision=precision,
                verified=self.profile.profile in self.config.verified_profiles,
                torch_device=self.profile.torch_device,
                allow_gpu=self.profile.allow_gpu,
                cuda_available=cuda_available,
                cpu_threads=threads,
                torch_num_threads=int(torch.get_num_threads()),
                cpu_affinity=affinity,
            )

    def device_info(self) -> DeviceInfo:
        if not self._started:
            return self.configure_runtime()
        import torch

        return DeviceInfo(
            profile=self.profile.profile,
            device=str(self.profile.perception.get("device", self.profile.torch_device)),
            precision=str(self.profile.perception.get("precision", "float32")),
            verified=self.profile.profile in self.config.verified_profiles,
            torch_device=self.profile.torch_device,
            allow_gpu=self.profile.allow_gpu,
            cuda_available=bool(torch.cuda.is_available()),
            cpu_threads=int(
                self.profile.perception.get("cpu_threads", self.config.worker.cpu_threads)
            ),
            torch_num_threads=int(torch.get_num_threads()),
        )

    # --------------------------------------------------------------- loading
    def get_detector(self) -> dict[str, Any]:
        with self._lock:
            if self._closed:
                raise PerceptionError(
                    "WORKER_CLOSED", "resource manager is closed", stage="resource_manager"
                )
            if self._detector is None:
                self.configure_runtime()
                loaded = self.registry.load_detector_processor_and_model()
                self._apply_device(loaded["model"], loaded["processor"])
                self._detector = loaded
                self._load_count["detector"] += 1
                self._last_load_s["detector"] = float(loaded["load_s"])
            return self._detector

    def get_segmenter(self) -> dict[str, Any]:
        with self._lock:
            if self._closed:
                raise PerceptionError(
                    "WORKER_CLOSED", "resource manager is closed", stage="resource_manager"
                )
            if self._segmenter is None:
                self.configure_runtime()
                loaded = self.registry.load_segmenter_processor_and_model()
                self._apply_device(loaded["model"], loaded["processor"])
                self._segmenter = loaded
                self._load_count["segmenter"] += 1
                self._last_load_s["segmenter"] = float(loaded["load_s"])
            return self._segmenter

    def _apply_device(self, model: Any, processor: Any) -> None:
        device_name = str(self.profile.perception.get("device", self.profile.torch_device))
        model.to(device_name)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)

    def maybe_release_after_request(self) -> None:
        keep = bool(
            self.profile.perception.get(
                "keep_models_resident_between_requests",
                not self.profile.release_models_after_inference,
            )
        )
        if not keep:
            self.release_all()

    def release_model(self, role: str) -> None:
        with self._lock:
            if role == "detector":
                if self._detector is not None:
                    self._detector = None
                    self._release_count["detector"] += 1
            elif role == "segmenter":
                if self._segmenter is not None:
                    self._segmenter = None
                    self._release_count["segmenter"] += 1
            else:
                raise ValueError(f"unknown model role {role!r}")
        gc.collect()
        self._empty_cache()

    def release_all(self) -> None:
        with self._lock:
            had_detector = self._detector is not None
            had_segmenter = self._segmenter is not None
            self._detector = None
            self._segmenter = None
            if had_detector:
                self._release_count["detector"] += 1
            if had_segmenter:
                self._release_count["segmenter"] += 1
        gc.collect()
        self._empty_cache()

    @staticmethod
    def _empty_cache() -> None:
        try:
            import torch

            if hasattr(torch, "cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()
            if hasattr(torch, "cpu") and hasattr(torch.cpu, "empty_cache"):
                torch.cpu.empty_cache()
        except Exception:  # noqa: BLE001
            pass

    def close(self) -> None:
        self.release_all()
        with self._lock:
            self._closed = True

    def release_on_shutdown(self) -> bool:
        return bool(self.profile.perception.get("release_models_on_worker_shutdown", True))

    def metadata(self) -> dict[str, Any]:
        with self._lock:
            return {
                "profile": self.profile.profile,
                "device": self.device_info().to_dict(),
                "load_counts": dict(self._load_count),
                "release_counts": dict(self._release_count),
                "last_load_s": dict(self._last_load_s),
                "detector_resident": self._detector is not None,
                "segmenter_resident": self._segmenter is not None,
                "sequential_model_residency": bool(self.profile.sequential_model_residency),
                "keep_models_resident_between_requests": bool(
                    self.profile.perception.get("keep_models_resident_between_requests", True)
                ),
            }

    def measure_memory_mib(self) -> dict[str, Any]:
        try:
            import psutil

            process = psutil.Process()
            rss = float(process.memory_info().rss) / (1024.0 * 1024.0)
            virtual = psutil.virtual_memory()
            swap = psutil.swap_memory()
            return {
                "process_rss_mib": round(rss, 2),
                "system_available_mib": round(float(virtual.available) / (1024.0 * 1024.0), 2),
                "system_total_mib": round(float(virtual.total) / (1024.0 * 1024.0), 2),
                "swap_used_mib": round(float(swap.used) / (1024.0 * 1024.0), 2),
                "measured_monotonic_s": time.monotonic(),
            }
        except Exception:  # noqa: BLE001
            return {}
