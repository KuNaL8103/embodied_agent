"""Loading and validation of local symbolic task-planning configuration."""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


class PlanningConfigError(ValueError):
    """Raised when config/planning.yaml is missing or invalid."""


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise PlanningConfigError(f"configuration file not found: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise PlanningConfigError(f"invalid YAML in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise PlanningConfigError(f"top-level YAML mapping expected in {path}")
    return data


def _require(mapping: Any, keys: tuple[str, ...], context: str) -> None:
    if not isinstance(mapping, dict):
        raise PlanningConfigError(f"{context} must be a mapping")
    missing = [key for key in keys if key not in mapping]
    if missing:
        raise PlanningConfigError(f"{context} is missing required keys: {', '.join(missing)}")


def _string(value: Any, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PlanningConfigError(f"{context} must be a non-empty string")
    return value.strip()


def _bool(value: Any, context: str) -> bool:
    if not isinstance(value, bool):
        raise PlanningConfigError(f"{context} must be a boolean")
    return value


def _number(
    value: Any,
    context: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    exclusive_minimum: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PlanningConfigError(f"{context} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise PlanningConfigError(f"{context} must be finite")
    if minimum is not None:
        if exclusive_minimum and number <= minimum:
            raise PlanningConfigError(f"{context} must be > {minimum}")
        if not exclusive_minimum and number < minimum:
            raise PlanningConfigError(f"{context} must be >= {minimum}")
    if maximum is not None and number > maximum:
        raise PlanningConfigError(f"{context} must be <= {maximum}")
    return number


def _integer(
    value: Any,
    context: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise PlanningConfigError(f"{context} must be an integer")
    if minimum is not None and value < minimum:
        raise PlanningConfigError(f"{context} must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise PlanningConfigError(f"{context} must be <= {maximum}")
    return int(value)


def find_project_root(start: Path | None = None) -> Path:
    if start is not None:
        candidate = Path(start).resolve()
        if (candidate / "config").is_dir():
            return candidate
        for parent in candidate.parents:
            if (parent / "config").is_dir():
                return parent
    env = os.environ.get("EMBODIED_AGENT_ROOT")
    if env and (Path(env) / "config").is_dir():
        return Path(env).resolve()
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "config").is_dir():
            return parent
    raise PlanningConfigError("could not locate repository config directory")


def default_config_dir() -> Path:
    env = os.environ.get("EMBODIED_AGENT_ROOT")
    if env:
        candidate = Path(env) / "config"
        if (candidate / "planning.yaml").is_file():
            return candidate.resolve()
    try:
        candidate = find_project_root() / "config"
        if (candidate / "planning.yaml").is_file():
            return candidate.resolve()
    except PlanningConfigError:
        pass
    here = Path(__file__).resolve()
    for parent in here.parents:
        for candidate in (
            parent / "config",
            parent / "share" / "embodied_task_planning" / "config",
        ):
            if (candidate / "planning.yaml").is_file():
                return candidate.resolve()
    raise PlanningConfigError(
        "could not locate planning.yaml; set EMBODIED_AGENT_ROOT or pass config_dir"
    )


@dataclass(frozen=True)
class PlanningFilesConfig:
    catalog_file: str
    skills_config_file: str
    scene_config_file: str
    safety_config_file: str


@dataclass(frozen=True)
class PromptConfig:
    version: str
    max_examples: int
    max_catalog_description_chars: int
    max_scene_relations: int


@dataclass(frozen=True)
class LlmConfig:
    backend: str
    endpoint: str
    model: str
    expected_digest: str
    temperature: float
    seed: int
    num_ctx: int
    num_predict: int
    num_thread: int
    timeout_s: float
    keep_alive: str
    think: bool
    max_retries: int
    retry_backoff_s: float
    max_output_chars: int
    http_connect_timeout_s: float


@dataclass(frozen=True)
class PlanningLimitsConfig:
    max_plan_steps: int
    max_repair_attempts: int
    max_instruction_chars: int
    max_scene_objects: int
    max_referring_expressions: int
    max_perception_queries: int
    max_query_chars: int
    container_capacity_fill_fraction: float
    container_capacity_max_objects: int
    max_reach_m: float
    min_reach_m: float
    size_tie_tolerance_m3: float
    allowed_scene_freshness: tuple[str, ...]
    require_planning_usable: bool
    max_scene_age_sim_s: float
    max_scene_age_wall_s: float
    trace_dir: str
    trace_enabled: bool


@dataclass(frozen=True)
class NodeConfig:
    action_name: str
    scene_graph_topic: str
    get_graph_service: str
    max_concurrent_requests: int
    default_timeout_s: float
    max_timeout_s: float
    service_call_timeout_s: float
    reject_recorded_scene: bool


@dataclass(frozen=True)
class PlanningConfig:
    schema_version: int
    files: PlanningFilesConfig
    prompt: PromptConfig
    llm: LlmConfig
    planning: PlanningLimitsConfig
    node: NodeConfig
    config_path: str
    config_hash: str

    def resolve_file(self, name: str) -> Path:
        return Path(self.config_path).parent / name


def load_planning_config(
    config_dir: Path | str | None = None,
    *,
    config_file: Path | str | None = None,
) -> PlanningConfig:
    if config_file is not None:
        path = Path(config_file).resolve()
        if not path.is_file():
            raise PlanningConfigError(f"configuration file not found: {path}")
    else:
        directory = Path(config_dir).resolve() if config_dir else default_config_dir()
        path = directory / "planning.yaml"
    raw_path = path
    data = _load_yaml(raw_path)
    _require(data, ("task_planning",), "planning config")
    block = data["task_planning"]
    _require(
        block,
        ("schema_version", "files", "prompt", "llm", "planning", "node"),
        "task_planning",
    )
    version = block["schema_version"]
    if version != 1:
        raise PlanningConfigError("task_planning.schema_version must be 1")

    files = block["files"]
    _require(
        files,
        (
            "catalog_file",
            "skills_config_file",
            "scene_config_file",
            "safety_config_file",
        ),
        "task_planning.files",
    )
    files_cfg = PlanningFilesConfig(
        catalog_file=_string(files["catalog_file"], "files.catalog_file"),
        skills_config_file=_string(files["skills_config_file"], "files.skills_config_file"),
        scene_config_file=_string(files["scene_config_file"], "files.scene_config_file"),
        safety_config_file=_string(files["safety_config_file"], "files.safety_config_file"),
    )

    prompt = block["prompt"]
    _require(
        prompt,
        ("version", "max_examples", "max_catalog_description_chars", "max_scene_relations"),
        "task_planning.prompt",
    )
    prompt_cfg = PromptConfig(
        version=_string(prompt["version"], "prompt.version"),
        max_examples=_integer(prompt["max_examples"], "prompt.max_examples", minimum=0, maximum=8),
        max_catalog_description_chars=_integer(
            prompt["max_catalog_description_chars"],
            "prompt.max_catalog_description_chars",
            minimum=40,
            maximum=400,
        ),
        max_scene_relations=_integer(
            prompt["max_scene_relations"], "prompt.max_scene_relations", minimum=0, maximum=512
        ),
    )

    llm = block["llm"]
    _require(
        llm,
        (
            "backend",
            "endpoint",
            "model",
            "expected_digest",
            "temperature",
            "seed",
            "num_ctx",
            "num_predict",
            "num_thread",
            "timeout_s",
            "keep_alive",
            "think",
            "max_retries",
            "retry_backoff_s",
            "max_output_chars",
            "http_connect_timeout_s",
        ),
        "task_planning.llm",
    )
    if llm["backend"] != "ollama":
        raise PlanningConfigError("llm.backend must be ollama")
    endpoint = _string(llm["endpoint"], "llm.endpoint")
    if not endpoint.startswith(("http://127.0.0.1", "http://localhost", "http://[::1]")):
        raise PlanningConfigError("llm.endpoint must be a local loopback Ollama endpoint")
    expected_digest = llm["expected_digest"]
    if expected_digest is None:
        expected_digest = ""
    if not isinstance(expected_digest, str):
        raise PlanningConfigError("llm.expected_digest must be a string")
    expected_digest = expected_digest.strip().lower()
    if expected_digest and (
        len(expected_digest) != 64 or any(ch not in "0123456789abcdef" for ch in expected_digest)
    ):
        raise PlanningConfigError("llm.expected_digest must be a 64-character sha256 hex digest")
    if llm["think"] is not False:
        raise PlanningConfigError("llm.think must be false to disable hidden thinking output")
    keep_alive_raw = llm["keep_alive"]
    if isinstance(keep_alive_raw, bool):
        raise PlanningConfigError("llm.keep_alive must be a string duration or integer seconds")
    if isinstance(keep_alive_raw, int):
        keep_alive = str(keep_alive_raw)
    else:
        keep_alive = _string(keep_alive_raw, "llm.keep_alive")
    llm_cfg = LlmConfig(
        backend="ollama",
        endpoint=endpoint.rstrip("/"),
        model=_string(llm["model"], "llm.model"),
        expected_digest=expected_digest,
        temperature=_number(llm["temperature"], "llm.temperature", minimum=0.0, maximum=0.0),
        seed=_integer(llm["seed"], "llm.seed", minimum=0, maximum=2**31 - 1),
        num_ctx=_integer(llm["num_ctx"], "llm.num_ctx", minimum=512, maximum=16384),
        num_predict=_integer(llm["num_predict"], "llm.num_predict", minimum=64, maximum=4096),
        num_thread=_integer(llm["num_thread"], "llm.num_thread", minimum=1, maximum=16),
        timeout_s=_number(
            llm["timeout_s"], "llm.timeout_s", minimum=1.0, exclusive_minimum=True, maximum=600.0
        ),
        keep_alive=keep_alive,
        think=False,
        max_retries=_integer(llm["max_retries"], "llm.max_retries", minimum=0, maximum=3),
        retry_backoff_s=_number(
            llm["retry_backoff_s"], "llm.retry_backoff_s", minimum=0.0, maximum=10.0
        ),
        max_output_chars=_integer(
            llm["max_output_chars"], "llm.max_output_chars", minimum=1024, maximum=1_000_000
        ),
        http_connect_timeout_s=_number(
            llm["http_connect_timeout_s"],
            "llm.http_connect_timeout_s",
            minimum=0.5,
            exclusive_minimum=True,
            maximum=60.0,
        ),
    )

    planning = block["planning"]
    _require(
        planning,
        (
            "max_plan_steps",
            "max_repair_attempts",
            "max_instruction_chars",
            "max_scene_objects",
            "max_referring_expressions",
            "max_perception_queries",
            "max_query_chars",
            "container_capacity_fill_fraction",
            "container_capacity_max_objects",
            "max_reach_m",
            "min_reach_m",
            "size_tie_tolerance_m3",
            "allowed_scene_freshness",
            "require_planning_usable",
            "max_scene_age_sim_s",
            "max_scene_age_wall_s",
            "trace_dir",
            "trace_enabled",
        ),
        "task_planning.planning",
    )
    freshness = planning["allowed_scene_freshness"]
    if (
        not isinstance(freshness, list)
        or not freshness
        or not all(isinstance(v, str) and v for v in freshness)
    ):
        raise PlanningConfigError("planning.allowed_scene_freshness must be a non-empty list")
    allowed_freshness = tuple(str(v).upper() for v in freshness)
    unknown_freshness = set(allowed_freshness) - {
        "CURRENT",
        "STABLE_AGED",
        "STALE",
        "RESET_INVALIDATED",
        "TF_UNAVAILABLE",
    }
    if unknown_freshness:
        raise PlanningConfigError(
            f"planning.allowed_scene_freshness has unknown values: {sorted(unknown_freshness)}"
        )
    min_reach = _number(planning["min_reach_m"], "planning.min_reach_m", minimum=0.0)
    max_reach = _number(planning["max_reach_m"], "planning.max_reach_m", minimum=0.05)
    if min_reach >= max_reach:
        raise PlanningConfigError("planning.min_reach_m must be smaller than max_reach_m")
    planning_cfg = PlanningLimitsConfig(
        max_plan_steps=_integer(
            planning["max_plan_steps"], "planning.max_plan_steps", minimum=1, maximum=64
        ),
        max_repair_attempts=_integer(
            planning["max_repair_attempts"], "planning.max_repair_attempts", minimum=0, maximum=2
        ),
        max_instruction_chars=_integer(
            planning["max_instruction_chars"],
            "planning.max_instruction_chars",
            minimum=16,
            maximum=4000,
        ),
        max_scene_objects=_integer(
            planning["max_scene_objects"], "planning.max_scene_objects", minimum=1, maximum=256
        ),
        max_referring_expressions=_integer(
            planning["max_referring_expressions"],
            "planning.max_referring_expressions",
            minimum=1,
            maximum=32,
        ),
        max_perception_queries=_integer(
            planning["max_perception_queries"],
            "planning.max_perception_queries",
            minimum=1,
            maximum=64,
        ),
        max_query_chars=_integer(
            planning["max_query_chars"], "planning.max_query_chars", minimum=16, maximum=240
        ),
        container_capacity_fill_fraction=_number(
            planning["container_capacity_fill_fraction"],
            "planning.container_capacity_fill_fraction",
            minimum=0.05,
            exclusive_minimum=True,
            maximum=1.0,
        ),
        container_capacity_max_objects=_integer(
            planning["container_capacity_max_objects"],
            "planning.container_capacity_max_objects",
            minimum=1,
            maximum=64,
        ),
        max_reach_m=max_reach,
        min_reach_m=min_reach,
        size_tie_tolerance_m3=_number(
            planning["size_tie_tolerance_m3"],
            "planning.size_tie_tolerance_m3",
            minimum=0.0,
            exclusive_minimum=True,
            maximum=1.0,
        ),
        allowed_scene_freshness=allowed_freshness,
        require_planning_usable=_bool(
            planning["require_planning_usable"], "planning.require_planning_usable"
        ),
        max_scene_age_sim_s=_number(
            planning["max_scene_age_sim_s"], "planning.max_scene_age_sim_s", minimum=0.0
        ),
        max_scene_age_wall_s=_number(
            planning["max_scene_age_wall_s"], "planning.max_scene_age_wall_s", minimum=0.0
        ),
        trace_dir=_string(planning["trace_dir"], "planning.trace_dir"),
        trace_enabled=_bool(planning["trace_enabled"], "planning.trace_enabled"),
    )

    node = block["node"]
    _require(
        node,
        (
            "action_name",
            "scene_graph_topic",
            "get_graph_service",
            "max_concurrent_requests",
            "default_timeout_s",
            "max_timeout_s",
            "service_call_timeout_s",
            "reject_recorded_scene",
        ),
        "task_planning.node",
    )
    default_timeout = _number(node["default_timeout_s"], "node.default_timeout_s", minimum=1.0)
    max_timeout = _number(node["max_timeout_s"], "node.max_timeout_s", minimum=1.0)
    if default_timeout > max_timeout:
        raise PlanningConfigError("node.default_timeout_s must be <= node.max_timeout_s")
    node_cfg = NodeConfig(
        action_name=_string(node["action_name"], "node.action_name"),
        scene_graph_topic=_string(node["scene_graph_topic"], "node.scene_graph_topic"),
        get_graph_service=_string(node["get_graph_service"], "node.get_graph_service"),
        max_concurrent_requests=_integer(
            node["max_concurrent_requests"],
            "node.max_concurrent_requests",
            minimum=1,
            maximum=4,
        ),
        default_timeout_s=default_timeout,
        max_timeout_s=max_timeout,
        service_call_timeout_s=_number(
            node["service_call_timeout_s"],
            "node.service_call_timeout_s",
            minimum=0.1,
            exclusive_minimum=True,
            maximum=60.0,
        ),
        reject_recorded_scene=_bool(node["reject_recorded_scene"], "node.reject_recorded_scene"),
    )

    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    config_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return PlanningConfig(
        schema_version=1,
        files=files_cfg,
        prompt=prompt_cfg,
        llm=llm_cfg,
        planning=planning_cfg,
        node=node_cfg,
        config_path=str(path),
        config_hash=config_hash,
    )


def validate_planning_config_data(data: Any) -> None:
    """Structural validation entry point used by repository config validation."""

    if not isinstance(data, dict):
        raise PlanningConfigError("task_planning config must be a mapping")
    block = data.get("task_planning")
    if not isinstance(block, dict):
        raise PlanningConfigError("task_planning section missing")
    _require(
        block, ("schema_version", "files", "prompt", "llm", "planning", "node"), "task_planning"
    )
    llm = block.get("llm")
    if not isinstance(llm, dict):
        raise PlanningConfigError("task_planning.llm must be a mapping")
    if llm.get("backend") != "ollama":
        raise PlanningConfigError("llm.backend must be ollama")
    if llm.get("think") is not False:
        raise PlanningConfigError("llm.think must be false")
    endpoint = str(llm.get("endpoint", ""))
    if not endpoint.startswith(("http://127.0.0.1", "http://localhost", "http://[::1]")):
        raise PlanningConfigError("llm.endpoint must be local loopback")
    planning = block.get("planning")
    if not isinstance(planning, dict):
        raise PlanningConfigError("task_planning.planning must be a mapping")
    attempts = planning.get("max_repair_attempts")
    if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts > 2 or attempts < 0:
        raise PlanningConfigError("planning.max_repair_attempts must be in [0, 2]")
