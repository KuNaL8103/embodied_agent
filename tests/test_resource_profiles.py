"""Unit tests for resource-profile definitions and validation (Task 1)."""

from __future__ import annotations

from pathlib import Path

import pytest

from embodied_bringup.config_validation import (
    PROFILES,
    ConfigError,
    load_yaml,
    validate_profile,
)

ROOT = Path(__file__).resolve().parents[1]
PROFILE_DIR = ROOT / "config/profiles"

pytestmark = pytest.mark.unit


def load_profile(name: str) -> dict:
    return load_yaml(PROFILE_DIR / f"{name}.yaml")


@pytest.mark.parametrize("name", PROFILES)
def test_profile_files_exist_and_validate(name):
    profile = load_profile(name)
    validate_profile(profile, expected_profile=name)
    assert profile["profile"] == name
    assert profile["description"].strip()
    assert profile["resource_safety"]["explicit_command_timeouts"] is True
    assert profile["llm"]["backend"] == "ollama"
    assert profile["llm"]["think"] is False


def test_cpu_only_profile_contract():
    profile = load_profile("cpu_only")
    assert profile["torch_device"] == "cpu"
    assert profile["allow_gpu"] is False
    assert profile["max_gpu_models_resident"] == 0
    assert profile["llm"]["num_gpu"] == 0
    assert profile["resource_safety"]["monitor_ram"] is True
    assert profile["resource_safety"]["monitor_gpu_memory"] is False
    assert profile["resource_safety"]["gpu_temperature_limit_c"] is None


def test_gpu_profiles_have_safety_and_capacity_guards():
    split = load_profile("gpu_split")
    assert split["sequential_model_residency"] is True
    assert split["release_models_after_inference"] is True
    assert split["max_gpu_models_resident"] == 1
    assert split["requires_measured_capacity"] is True
    assert split["resource_safety"]["monitor_gpu_temperature"] is True
    assert split["resource_safety"]["gpu_temperature_limit_c"] > 0

    full = load_profile("gpu_full")
    assert full["max_gpu_models_resident"] >= 2
    assert full["requires_measured_capacity"] is True
    assert full["resource_safety"]["monitor_gpu_memory"] is True
    assert full["resource_safety"]["abort_on_thermal_limit"] is True


def test_cpu_profile_rejects_gpu_residency_and_llm_gpu_use():
    profile = load_profile("cpu_only")
    bad = dict(profile)
    bad["llm"] = dict(profile["llm"])
    bad["llm"]["num_gpu"] = 1
    with pytest.raises(ConfigError, match="num_gpu"):
        validate_profile(bad, expected_profile="cpu_only")

    bad = dict(profile)
    bad["max_gpu_models_resident"] = 1
    with pytest.raises(ConfigError, match="CPU-only"):
        validate_profile(bad, expected_profile="cpu_only")


def test_profile_rejects_inconsistent_torch_device_and_boolean_types():
    profile = load_profile("cpu_only")
    bad = dict(profile)
    bad["torch_device"] = "cuda"
    with pytest.raises(ConfigError, match="inconsistent"):
        validate_profile(bad)

    bad = dict(profile)
    bad["allow_gpu"] = "false"
    with pytest.raises(ConfigError, match="boolean"):
        validate_profile(bad)

    bad = dict(profile)
    bad["requires_measured_capacity"] = "yes"
    with pytest.raises(ConfigError):
        # Non-bool truthy values are rejected for booleans used in guards.
        validate_profile(bad, expected_profile="cpu_only")
