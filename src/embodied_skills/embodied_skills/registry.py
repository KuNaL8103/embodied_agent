"""Deterministic registry and catalog generation for implemented skills."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from .skill_base import Skill
from .skills_grasp import GraspSkill, PickSkill
from .skills_motion import MoveHomeSkill, MoveToPerceptionPoseSkill, ReachSkill, RetreatSkill
from .skills_place import PlaceSkill, PushSkill, ReleaseSkill, StackSkill

SKILL_CLASSES: tuple[type[Skill], ...] = (
    GraspSkill,
    MoveHomeSkill,
    MoveToPerceptionPoseSkill,
    PickSkill,
    PlaceSkill,
    PushSkill,
    ReachSkill,
    ReleaseSkill,
    RetreatSkill,
    StackSkill,
)

SKILLS: dict[str, Skill] = {cls.name: cls() for cls in SKILL_CLASSES}


def get_skill(name: str) -> Skill | None:
    return SKILLS.get(str(name or "").strip().lower())


def skill_names() -> list[str]:
    return sorted(SKILLS)


def catalog_payload(config: Any | None = None) -> dict[str, Any]:
    """Derive a deterministic catalog directly from implemented skill classes."""

    entries = []
    for name in sorted(SKILLS):
        skill = SKILLS[name]
        metadata = skill.metadata().model_dump(mode="json")
        entries.append(metadata)
    payload = {
        "schema_version": 1,
        "catalog_kind": "embodied_skill_catalog",
        "skills": entries,
    }
    if config is not None:
        payload["skills_config_hash"] = str(config.config_hash)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    payload["content_hash"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return payload


def catalog_yaml(config: Any | None = None) -> str:
    """Render deterministic YAML for config/skill_catalog.yaml."""

    import yaml

    payload = catalog_payload(config)
    return yaml.safe_dump(payload, sort_keys=True, allow_unicode=True, width=100)
