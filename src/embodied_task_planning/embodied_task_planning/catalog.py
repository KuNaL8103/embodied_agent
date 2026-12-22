"""Deterministic loading and validation of the generated skill catalog."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from .configuration import PlanningConfig


class CatalogError(ValueError):
    """Raised when the generated skill catalog is missing or inconsistent."""


class SkillCatalogEntry(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str = Field(min_length=1)
    description: str = ""
    parameters_model: str = ""
    parameters_schema: dict[str, Any] = Field(default_factory=dict)
    preconditions: list[str] = Field(default_factory=list)
    effects: list[str] = Field(default_factory=list)
    outcomes: list[str] = Field(default_factory=list)
    required_observations: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class SkillCatalogModel(BaseModel):
    model_config = ConfigDict(extra="allow")

    schema_version: int
    catalog_kind: str
    content_hash: str
    skills_config_hash: str = ""
    skills: list[SkillCatalogEntry]


@dataclass(frozen=True)
class SkillCatalog:
    entries: dict[str, SkillCatalogEntry]
    content_hash: str
    skills_config_hash: str
    schema_version: int
    source_path: str

    @property
    def skill_names(self) -> list[str]:
        return sorted(self.entries)

    def entry(self, name: str) -> SkillCatalogEntry | None:
        return self.entries.get(str(name))

    def prompt_summary(self, *, max_description_chars: int = 160) -> list[dict[str, Any]]:
        """Compact deterministic catalog summary derived from the actual catalog."""

        summary: list[dict[str, Any]] = []
        for name in self.skill_names:
            entry = self.entries[name]
            schema = entry.parameters_schema or {}
            properties = schema.get("properties", {})
            if not isinstance(properties, dict):
                properties = {}
            required = [str(v) for v in schema.get("required", [])]
            summary.append(
                {
                    "name": name,
                    "description": entry.description[: int(max_description_chars)].strip(),
                    "parameters": sorted(str(k) for k in properties),
                    "required": sorted(required),
                    "effects": list(entry.effects),
                    "destination_kinds": (
                        ["container", "marked_region", "relative_object", "support_object"]
                        if name == "place"
                        else []
                    ),
                }
            )
        return summary

    def validate_planner_parameter_subset(
        self, planner_fields_by_skill: dict[str, tuple[str, ...]]
    ) -> list[str]:
        """Verify planner-exposed required fields exist in catalog parameter schemas."""

        problems: list[str] = []
        for skill, fields in planner_fields_by_skill.items():
            entry = self.entries.get(skill)
            if entry is None:
                problems.append(f"planner skill {skill!r} missing from skill catalog")
                continue
            schema = entry.parameters_schema or {}
            properties = schema.get("properties", {})
            if not isinstance(properties, dict):
                problems.append(f"catalog entry {skill!r} has invalid parameters_schema")
                continue
            for field in fields:
                if field not in properties:
                    problems.append(
                        f"planner field {field!r} for skill {skill!r} is absent from catalog schema"
                    )
        return problems


def _recompute_content_hash(raw: dict[str, Any]) -> str:
    payload = {
        "schema_version": raw.get("schema_version"),
        "catalog_kind": raw.get("catalog_kind"),
        "skills": raw.get("skills", []),
    }
    if "skills_config_hash" in raw:
        payload["skills_config_hash"] = raw["skills_config_hash"]
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_skill_catalog(config: PlanningConfig, path: Path | str | None = None) -> SkillCatalog:
    catalog_path = (
        Path(path) if path is not None else config.resolve_file(config.files.catalog_file)
    )
    if not catalog_path.is_file():
        raise CatalogError(f"skill catalog not found: {catalog_path}")
    try:
        raw = yaml.safe_load(catalog_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise CatalogError(f"invalid YAML in skill catalog {catalog_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise CatalogError(f"skill catalog must be a YAML mapping: {catalog_path}")
    try:
        model = SkillCatalogModel.model_validate(raw)
    except Exception as exc:  # noqa: BLE001
        raise CatalogError(f"invalid skill catalog {catalog_path}: {exc}") from exc
    if model.schema_version != 1:
        raise CatalogError("skill catalog schema_version must be 1")
    if model.catalog_kind != "embodied_skill_catalog":
        raise CatalogError("skill catalog kind must be embodied_skill_catalog")
    recomputed = _recompute_content_hash(raw)
    if recomputed != model.content_hash:
        raise CatalogError(
            "skill catalog content_hash does not match catalog content "
            f"(recorded={model.content_hash}, recomputed={recomputed})"
        )
    names = [entry.name for entry in model.skills]
    if len(names) != len(set(names)):
        raise CatalogError("skill catalog contains duplicate skill names")
    entries = {entry.name: entry for entry in model.skills}
    catalog = SkillCatalog(
        entries=entries,
        content_hash=model.content_hash,
        skills_config_hash=model.skills_config_hash,
        schema_version=model.schema_version,
        source_path=str(catalog_path),
    )
    problems = catalog.validate_planner_parameter_subset(PLANNER_CATALOG_FIELDS)
    if problems:
        raise CatalogError("; ".join(problems))
    return catalog


# Fields exposed in the planner's strict skill-specific step schemas. These are
# a strict symbolic subset of the catalog parameters; execution-only numerical
# parameters (timeouts, grasp candidate indices, open widths, coordinates) are
# intentionally not exposed to the LLM and are defaulted by the skill layer.
PLANNER_CATALOG_FIELDS: dict[str, tuple[str, ...]] = {
    "grasp": ("target_object_id",),
    "pick": ("target_object_id",),
    "place": ("destination",),
    "stack": ("support_object_id",),
    "push": ("target_object_id", "destination_object_id"),
    "release": (),
    "retreat": (),
    "move_home": (),
    "move_to_perception_pose": (),
    "reach": ("target_pose",),
}
