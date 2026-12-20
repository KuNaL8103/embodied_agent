"""Typed collision geometry, allowed-contact policies, and provenance validation."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from embodied_sim.transforms import normalize_quat_xyzw

from .planning_types import FailureReason, GeometryType, Pose, Provenance


class CollisionObjectError(ValueError):
    """Invalid collision-object definition."""

    def __init__(self, message: str, reason: FailureReason = FailureReason.INVALID_GEOMETRY):
        super().__init__(message)
        self.reason = reason


_ID_PATTERN = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$")
_GROUP_ALIASES = {
    "fingers": ("left_finger", "right_finger"),
    "palm": ("hand",),
    "forearm": ("link4", "link5"),
}
_KNOWN_ROBOT_LINKS = frozenset(
    {
        "left_finger",
        "right_finger",
        "hand",
        "link0",
        "link1",
        "link2",
        "link3",
        "link4",
        "link5",
        "link6",
        "link7",
    }
)


@dataclass(frozen=True)
class CollisionObject:
    """Collision geometry with explicit provenance in a supported reference frame."""

    object_id: str
    geometry_type: GeometryType
    position_m: tuple[float, float, float]
    orientation_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    size_m: tuple[float, float, float] | None = None
    radius_m: float | None = None
    height_m: float | None = None
    frame_id: str = "world"
    padding_m: float = 0.0
    uncertainty_m: float = 0.0
    timestamp_s: float | None = None
    source: Provenance = Provenance.CONTROLLED_FIXTURE
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.object_id, str) or not _ID_PATTERN.match(self.object_id):
            raise CollisionObjectError(
                f"invalid object_id {self.object_id!r}; expected alphanumeric/underscore/dash/dot"
            )
        object.__setattr__(self, "geometry_type", _parse_geometry_type(self.geometry_type))
        object.__setattr__(self, "source", _parse_provenance(self.source))
        position = _finite_triplet(self.position_m, "position_m")
        object.__setattr__(self, "position_m", position)
        raw_orientation = tuple(float(v) for v in self.orientation_xyzw)
        if (
            len(raw_orientation) != 4
            or any(not math.isfinite(v) for v in raw_orientation)
            or sum(v * v for v in raw_orientation) <= 1e-12
        ):
            raise CollisionObjectError("orientation_xyzw must be a finite non-zero quaternion")
        object.__setattr__(self, "orientation_xyzw", normalize_quat_xyzw(raw_orientation))
        if not isinstance(self.frame_id, str) or not self.frame_id:
            raise CollisionObjectError("frame_id must be a non-empty string")
        padding = _finite_nonnegative(self.padding_m, "padding_m")
        uncertainty = _finite_nonnegative(self.uncertainty_m, "uncertainty_m")
        object.__setattr__(self, "padding_m", padding)
        object.__setattr__(self, "uncertainty_m", uncertainty)
        if self.timestamp_s is not None:
            stamp = float(self.timestamp_s)
            if not math.isfinite(stamp) or stamp < 0.0:
                raise CollisionObjectError("timestamp_s must be finite and non-negative")
            object.__setattr__(self, "timestamp_s", stamp)
        geometry = self.geometry_type
        if geometry in (GeometryType.BOX, GeometryType.OBB):
            if self.size_m is None:
                raise CollisionObjectError(f"{geometry.value} requires size_m (full extents)")
            size = _finite_triplet(self.size_m, "size_m")
            if any(v <= 0.0 for v in size):
                raise CollisionObjectError("size_m components must be positive")
            object.__setattr__(self, "size_m", size)
            if self.radius_m is not None or self.height_m is not None:
                raise CollisionObjectError(f"{geometry.value} does not use radius_m/height_m")
        elif geometry is GeometryType.SPHERE:
            radius = _finite_positive(self.radius_m, "radius_m")
            object.__setattr__(self, "radius_m", radius)
            if self.size_m is not None or self.height_m is not None:
                raise CollisionObjectError("sphere accepts only radius_m")
        elif geometry is GeometryType.CYLINDER:
            radius = _finite_positive(self.radius_m, "radius_m")
            height = _finite_positive(self.height_m, "height_m")
            object.__setattr__(self, "radius_m", radius)
            object.__setattr__(self, "height_m", height)
            if self.size_m is not None:
                raise CollisionObjectError("cylinder accepts radius_m and height_m")

    @property
    def effective_padding_m(self) -> float:
        return float(self.padding_m + self.uncertainty_m)

    @property
    def pose(self) -> Pose:
        return Pose(self.position_m, self.orientation_xyzw)

    def with_pose(
        self, position_m: np.ndarray, orientation_xyzw: tuple[float, float, float, float]
    ) -> CollisionObject:
        return CollisionObject(
            object_id=self.object_id,
            geometry_type=self.geometry_type,
            position_m=tuple(float(v) for v in position_m),  # type: ignore[arg-type]
            orientation_xyzw=orientation_xyzw,
            size_m=self.size_m,
            radius_m=self.radius_m,
            height_m=self.height_m,
            frame_id=self.frame_id,
            padding_m=self.padding_m,
            uncertainty_m=self.uncertainty_m,
            timestamp_s=self.timestamp_s,
            source=self.source,
            metadata=dict(self.metadata),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "object_id": self.object_id,
            "geometry_type": self.geometry_type.value,
            "position_m": [float(v) for v in self.position_m],
            "orientation_xyzw": [float(v) for v in self.orientation_xyzw],
            "size_m": [float(v) for v in self.size_m] if self.size_m is not None else None,
            "radius_m": self.radius_m,
            "height_m": self.height_m,
            "frame_id": self.frame_id,
            "padding_m": float(self.padding_m),
            "uncertainty_m": float(self.uncertainty_m),
            "timestamp_s": self.timestamp_s,
            "source": self.source.value,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CollisionObject:
        if not isinstance(payload, dict):
            raise CollisionObjectError("collision object must be a mapping")
        object_id = payload.get("object_id")
        geometry = payload.get("geometry_type", payload.get("type"))
        position = payload.get("position_m", payload.get("position"))
        if geometry is None:
            raise CollisionObjectError("collision object missing geometry_type")
        if position is None:
            raise CollisionObjectError("collision object missing position_m")
        size = payload.get("size_m", payload.get("size"))
        radius = payload.get("radius_m", payload.get("radius"))
        height = payload.get("height_m", payload.get("height"))
        orientation = payload.get(
            "orientation_xyzw", payload.get("orientation", (0.0, 0.0, 0.0, 1.0))
        )
        try:
            source = _parse_provenance(payload.get("source", "controlled_fixture"))
            obj = cls(
                object_id=str(object_id) if object_id is not None else "",
                geometry_type=_parse_geometry_type(geometry),
                position_m=tuple(float(v) for v in position),  # type: ignore[arg-type]
                orientation_xyzw=tuple(float(v) for v in orientation),  # type: ignore[arg-type]
                size_m=tuple(float(v) for v in size) if size is not None else None,  # type: ignore[arg-type]
                radius_m=float(radius) if radius is not None else None,
                height_m=float(height) if height is not None else None,
                frame_id=str(payload.get("frame_id", "world")),
                padding_m=float(payload.get("padding_m", 0.0)),
                uncertainty_m=float(payload.get("uncertainty_m", 0.0)),
                timestamp_s=(
                    float(payload["timestamp_s"])
                    if payload.get("timestamp_s") is not None
                    else None
                ),
                source=source,
                metadata=dict(payload.get("metadata", {})),
            )
        except CollisionObjectError:
            raise
        except (TypeError, ValueError) as exc:
            raise CollisionObjectError(f"invalid collision object payload: {exc}") from exc
        return obj


@dataclass(frozen=True)
class AllowedContactPolicy:
    context_id: str
    robot_links: tuple[str, ...]
    object_ids: tuple[str, ...]
    reason: str = ""
    # Optional narrow carried-object support contact exemptions. These only
    # skip the carried-object pair against the explicitly listed support
    # collision object IDs (or the static table when flagged); every other
    # carried/environment and robot/environment pair remains checked.
    carried_contact_object_ids: tuple[str, ...] = ()
    allow_carried_table_contact: bool = False

    def __post_init__(self) -> None:
        if not self.context_id or not isinstance(self.context_id, str):
            raise CollisionObjectError("allowed contact policy requires a context_id")
        links = tuple(str(v) for v in self.robot_links)
        object_ids = tuple(str(v) for v in self.object_ids)
        carried_ids = tuple(str(v) for v in self.carried_contact_object_ids)
        carried_ids = tuple(v for v in carried_ids if v)
        if not links and not carried_ids and not bool(self.allow_carried_table_contact):
            raise CollisionObjectError("allowed contact policy requires robot_links")
        for link in links:
            if link not in _KNOWN_ROBOT_LINKS and link not in _GROUP_ALIASES:
                raise CollisionObjectError(
                    f"unknown robot link group/name in allowed contact: {link}"
                )
        if not object_ids and not carried_ids and not bool(self.allow_carried_table_contact):
            raise CollisionObjectError("allowed contact policy requires object_ids")
        object.__setattr__(self, "robot_links", links)
        object.__setattr__(self, "object_ids", object_ids)
        object.__setattr__(self, "carried_contact_object_ids", carried_ids)

    def expanded_robot_links(self) -> frozenset[str]:
        links: set[str] = set()
        for link in self.robot_links:
            if link in _GROUP_ALIASES:
                links.update(_GROUP_ALIASES[link])
            else:
                links.add(link)
        return frozenset(links)

    def as_dict(self) -> dict[str, Any]:
        return {
            "context_id": self.context_id,
            "robot_links": list(self.robot_links),
            "object_ids": list(self.object_ids),
            "reason": self.reason,
            "carried_contact_object_ids": list(self.carried_contact_object_ids),
            "allow_carried_table_contact": bool(self.allow_carried_table_contact),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> AllowedContactPolicy:
        if not isinstance(payload, dict):
            raise CollisionObjectError("allowed contact policy must be a mapping")
        links = payload.get("robot_links")
        object_ids = payload.get("object_ids")
        if not isinstance(links, list) or not isinstance(object_ids, list):
            raise CollisionObjectError("allowed contact policy requires robot_links and object_ids")
        carried_ids = payload.get("carried_contact_object_ids", [])
        if not isinstance(carried_ids, list):
            raise CollisionObjectError("carried_contact_object_ids must be a list")
        return cls(
            context_id=str(payload.get("context_id", "")),
            robot_links=tuple(str(v) for v in links),
            object_ids=tuple(str(v) for v in object_ids),
            reason=str(payload.get("reason", "")),
            carried_contact_object_ids=tuple(str(v) for v in carried_ids),
            allow_carried_table_contact=bool(payload.get("allow_carried_table_contact", False)),
        )


@dataclass(frozen=True)
class CarriedObjectAttachment:
    collision_object: CollisionObject
    pose_in_tcp: Pose

    def as_dict(self) -> dict[str, Any]:
        return {
            "collision_object": self.collision_object.as_dict(),
            "pose_in_tcp": self.pose_in_tcp.to_dict(),
        }


def parse_allowed_contacts(payload: Any) -> tuple[AllowedContactPolicy, ...]:
    if payload is None:
        return ()
    if not isinstance(payload, list):
        raise CollisionObjectError("allowed_contacts must be a list")
    return tuple(AllowedContactPolicy.from_dict(item) for item in payload)


def _parse_geometry_type(value: Any) -> GeometryType:
    if isinstance(value, GeometryType):
        return value
    try:
        return GeometryType(str(value).lower())
    except ValueError as exc:
        raise CollisionObjectError(
            f"unsupported geometry_type {value!r}; expected box, obb, sphere, cylinder"
        ) from exc


def _parse_provenance(value: Any) -> Provenance:
    if isinstance(value, Provenance):
        return value
    try:
        return Provenance(str(value).lower())
    except ValueError as exc:
        raise CollisionObjectError(
            f"unsupported collision-object provenance {value!r}",
            reason=FailureReason.INVALID_PROVENANCE,
        ) from exc


def _finite_triplet(value: Any, name: str) -> tuple[float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise CollisionObjectError(f"{name} must have three components")
    result = []
    for component in value:
        if isinstance(component, bool) or not isinstance(component, (int, float)):
            raise CollisionObjectError(f"{name} components must be numbers")
        number = float(component)
        if not math.isfinite(number):
            raise CollisionObjectError(f"{name} components must be finite")
        result.append(number)
    return (result[0], result[1], result[2])


def _finite_positive(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CollisionObjectError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise CollisionObjectError(f"{name} must be finite and positive")
    return number


def _finite_nonnegative(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CollisionObjectError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise CollisionObjectError(f"{name} must be finite and non-negative")
    return number
