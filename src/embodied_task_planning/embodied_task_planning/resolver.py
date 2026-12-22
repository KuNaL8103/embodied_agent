"""Deterministic referring-expression resolution against a scene graph."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from embodied_scene.graph import ObjectNodeModel, SceneGraphModel

from .configuration import PlanningConfig

COLOR_TERMS = {
    "red",
    "green",
    "blue",
    "yellow",
    "orange",
    "purple",
    "pink",
    "brown",
    "cyan",
    "white",
    "black",
    "gray",
    "grey",
}

CATEGORY_QUERY_PHRASES = {
    "cube": "cube",
    "rectangular_block": "rectangular block",
    "block": "block",
    "cylinder": "cylinder",
    "container": "container",
    "tray": "tray",
    "cup": "cup",
    "apple": "apple",
    "orange": "orange",
    "fruit": "fruit",
    "elongated_fruit": "elongated fruit",
    "marked_region": "marked region",
    "object": "object",
    "unknown_obstacle": "unknown obstacle",
}

_MANIPULABLE_SHAPES = frozenset({"box", "cylinder", "sphere", "cup", "elongated"})
_BLOCK_LABELS = frozenset({"cube", "block", "rectangular block", "rectangular_block", "cuboid"})
_FRUIT_LABELS = frozenset(
    {
        "apple",
        "orange",
        "orange fruit",
        "fruit",
        "elongated fruit",
        "elongated_fruit",
        "banana",
        "banana like object",
        "banana-like object",
    }
)
_RELATION_PREDICATES = {
    "left_of": ("left_of",),
    "right_of": ("right_of",),
    "in_front_of": ("in_front_of",),
    "behind": ("behind",),
    "near": ("near",),
    "on_top_of": ("on_top_of", "supported_by"),
    "inside": ("inside",),
}


@dataclass(frozen=True)
class ReferenceExpression:
    ref_id: str
    role: str
    phrase: str
    category: str | None = None
    color: str | None = None
    size: str | None = None
    spatial_relation: str | None = None
    spatial_reference: ReferenceExpression | None = None
    quantifier: str = "unique"
    count: int | None = None
    destination_kind: str | None = None
    obstruction_target: ReferenceExpression | None = None
    distinct_from: list[str] = field(default_factory=list)
    designated: bool = False

    def semantic_key(self) -> tuple[Any, ...]:
        spatial = None
        if self.spatial_reference is not None:
            spatial = (
                self.spatial_relation,
                self.spatial_reference.semantic_key(),
            )
        obstruction = (
            self.obstruction_target.semantic_key() if self.obstruction_target is not None else None
        )
        return (
            self.role,
            self.category,
            self.color,
            self.size,
            self.quantifier,
            self.count,
            self.destination_kind,
            spatial,
            obstruction,
            self.designated,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "ref_id": self.ref_id,
            "role": self.role,
            "phrase": self.phrase,
            "category": self.category,
            "color": self.color,
            "size": self.size,
            "spatial_relation": self.spatial_relation,
            "spatial_reference": (
                self.spatial_reference.to_dict() if self.spatial_reference is not None else None
            ),
            "quantifier": self.quantifier,
            "count": self.count,
            "destination_kind": self.destination_kind,
            "obstruction_target": (
                self.obstruction_target.to_dict() if self.obstruction_target is not None else None
            ),
            "designated": bool(self.designated),
        }


@dataclass
class ReferenceResolution:
    ref_id: str
    role: str
    phrase: str
    status: str  # RESOLVED | AMBIGUOUS | NOT_FOUND | UNCERTAIN | UNSUPPORTED
    object_ids: list[str] = field(default_factory=list)
    candidate_ids: list[str] = field(default_factory=list)
    reason_code: str = ""
    message: str = ""
    perception_query: str = ""
    warnings: list[str] = field(default_factory=list)

    @property
    def resolved(self) -> bool:
        return self.status == "RESOLVED"

    @property
    def resolved_object_id(self) -> str:
        return self.object_ids[0] if len(self.object_ids) == 1 else ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "ref_id": self.ref_id,
            "role": self.role,
            "phrase": self.phrase,
            "status": self.status,
            "object_ids": list(self.object_ids),
            "candidate_ids": list(self.candidate_ids),
            "reason_code": self.reason_code,
            "message": self.message,
            "perception_query": self.perception_query,
            "warnings": list(self.warnings),
        }


def normalize_text(value: str) -> str:
    return " ".join(str(value or "").strip().lower().replace("_", " ").split())


def normalize_color(value: str | None) -> str | None:
    if value is None:
        return None
    color = str(value).strip().lower()
    if color == "grey":
        color = "gray"
    return color or None


def category_query_phrase(expr: ReferenceExpression) -> str:
    base_category = expr.category or "object"
    base = CATEGORY_QUERY_PHRASES.get(base_category, base_category.replace("_", " "))
    if expr.color and base_category not in ("marked_region", "unknown_obstacle"):
        if not base.startswith(expr.color + " "):
            base = f"{expr.color} {base}"
    return " ".join(base.split())[:120]


def _node_label_tokens(node: ObjectNodeModel) -> set[str]:
    labels: set[str] = set()
    for raw in [node.label, *list(node.aliases)]:
        normalized = normalize_text(raw)
        if normalized:
            labels.add(normalized)
            labels.add(normalized.replace(" ", "_"))
    return labels


def _matches_category(node: ObjectNodeModel, category: str | None) -> bool:
    if category is None:
        category = "object"
    label_norm = normalize_text(node.label)
    tokens = _node_label_tokens(node)
    shape = str(node.shape or "").lower()
    kind = str(node.node_kind or "")
    if category == "marked_region":
        return kind == "visual_region" or "marked region" in tokens
    if category == "unknown_obstacle":
        return kind == "unknown_obstacle" or bool(node.is_unknown_obstacle)
    if kind != "semantic_object" or node.is_unknown_obstacle:
        return False
    if category == "object":
        if label_norm in ("container", "tray"):
            return False
        return shape in _MANIPULABLE_SHAPES
    if category == "cube":
        return "cube" in tokens or "cuboid" in tokens
    if category == "rectangular_block":
        return "rectangular block" in tokens or "rectangular_block" in tokens
    if category == "block":
        return bool(tokens & _BLOCK_LABELS)
    if category == "cylinder":
        return "cylinder" in tokens
    if category == "container":
        return bool(tokens & {"container", "bin"})
    if category == "tray":
        return bool(tokens & {"tray"})
    if category == "cup":
        return bool(tokens & {"cup", "mug", "bowl"})
    if category == "apple":
        return "apple" in tokens
    if category == "orange":
        return "orange" in tokens or "orange fruit" in tokens
    if category in ("fruit", "fruits"):
        return bool(tokens & _FRUIT_LABELS) or "fruit" in tokens
    if category == "elongated_fruit":
        return bool(tokens & {"elongated fruit", "elongated_fruit", "banana", "banana like object"})
    return False


def _is_reliable_node(node: ObjectNodeModel) -> tuple[bool, str]:
    if str(node.visibility_state or "").upper() != "VISIBLE":
        return False, "NOT_VISIBLE"
    tracking = str(node.tracking_state or "").upper()
    if tracking in ("LOST", "STALE", "OCCLUDED"):
        return False, "TRACKING_UNSTABLE"
    return True, ""


def _color_matches(node: ObjectNodeModel, expected: str | None) -> tuple[bool, bool]:
    """Return (matched, uncertain)."""

    if expected is None:
        return True, False
    if bool(node.color_unknown) or bool(node.color_ambiguous):
        return False, True
    actual = normalize_color(node.color)
    if not actual or actual == "unknown":
        return False, True
    return actual == expected, False


def _relation_matches(
    graph: SceneGraphModel,
    subject_id: str,
    object_id: str,
    relation: str,
) -> tuple[bool, bool]:
    predicates = _RELATION_PREDICATES.get(relation, (relation,))
    asserted = False
    uncertain = False
    for rel in graph.relations:
        if (
            rel.subject_id == subject_id
            and rel.object_id == object_id
            and rel.predicate in predicates
        ):
            if rel.status == "ASSERTED":
                asserted = True
            elif rel.status == "UNCERTAIN":
                uncertain = True
    return asserted, uncertain


def resolve_reference(
    expr: ReferenceExpression,
    graph: SceneGraphModel,
    config: PlanningConfig,
    *,
    allow_empty_obstruction: bool = False,
) -> ReferenceResolution:
    """Resolve one expression deterministically; never fabricated identifiers."""

    query = category_query_phrase(expr)
    if expr.obstruction_target is not None:
        target_res = resolve_reference(expr.obstruction_target, graph, config)
        if not target_res.resolved or len(target_res.object_ids) != 1:
            return ReferenceResolution(
                ref_id=expr.ref_id,
                role=expr.role,
                phrase=expr.phrase,
                status=("AMBIGUOUS" if target_res.status == "AMBIGUOUS" else "NOT_FOUND"),
                candidate_ids=list(target_res.candidate_ids or target_res.object_ids),
                reason_code=f"OBSTRUCTION_TARGET_{target_res.status}",
                message=(
                    f"could not uniquely resolve obstruction target "
                    f"{expr.obstruction_target.phrase!r}: {target_res.message}"
                ),
                perception_query=target_res.perception_query or query,
            )
        target_id = target_res.object_ids[0]
        asserted_subjects: list[str] = []
        uncertain_subjects: list[str] = []
        for rel in graph.relations:
            if rel.predicate != "obstructing" or rel.object_id != target_id:
                continue
            node = graph.object_by_id(rel.subject_id)
            if node is None:
                continue
            if (
                expr.category
                and expr.category != "object"
                and not _matches_category(node, expr.category)
            ):
                continue
            if rel.status == "ASSERTED":
                asserted_subjects.append(rel.subject_id)
            elif rel.status == "UNCERTAIN":
                uncertain_subjects.append(rel.subject_id)
        asserted_subjects = sorted(set(asserted_subjects))
        uncertain_subjects = sorted(set(uncertain_subjects) - set(asserted_subjects))
        if not asserted_subjects and not uncertain_subjects:
            if allow_empty_obstruction and expr.quantifier == "all":
                return ReferenceResolution(
                    ref_id=expr.ref_id,
                    role=expr.role,
                    phrase=expr.phrase,
                    status="RESOLVED",
                    object_ids=[],
                    reason_code="NO_ASSERTED_OBSTRUCTION",
                    message="no observed object obstructs the target",
                    perception_query=query,
                )
            return ReferenceResolution(
                ref_id=expr.ref_id,
                role=expr.role,
                phrase=expr.phrase,
                status="NOT_FOUND",
                reason_code="NO_OBSERVED_OBSTRUCTION",
                message=f"no observed obstruction relation targets {target_id}",
                perception_query=target_res.perception_query or query,
            )
        if uncertain_subjects:
            return ReferenceResolution(
                ref_id=expr.ref_id,
                role=expr.role,
                phrase=expr.phrase,
                status="UNCERTAIN",
                candidate_ids=sorted(set(asserted_subjects) | set(uncertain_subjects)),
                reason_code="UNCERTAIN_OBSTRUCTION",
                message="obstruction relation is uncertain; re-observe before acting",
                perception_query=target_res.perception_query or query,
            )
        if expr.quantifier == "all":
            return ReferenceResolution(
                ref_id=expr.ref_id,
                role=expr.role,
                phrase=expr.phrase,
                status="RESOLVED",
                object_ids=asserted_subjects,
                reason_code="RESOLVED_OBSTRUCTION_ALL",
                message=f"resolved {len(asserted_subjects)} obstructing object(s)",
                perception_query=target_res.perception_query or query,
            )
        if len(asserted_subjects) == 1:
            return ReferenceResolution(
                ref_id=expr.ref_id,
                role=expr.role,
                phrase=expr.phrase,
                status="RESOLVED",
                object_ids=asserted_subjects,
                reason_code="RESOLVED_OBSTRUCTION",
                message="resolved unique obstructing object",
                perception_query=target_res.perception_query or query,
            )
        return ReferenceResolution(
            ref_id=expr.ref_id,
            role=expr.role,
            phrase=expr.phrase,
            status="AMBIGUOUS",
            candidate_ids=asserted_subjects,
            reason_code="MULTIPLE_OBSTRUCTING_OBJECTS",
            message=(
                f"{len(asserted_subjects)} objects obstruct {target_id}; "
                "specify which one or use an explicit quantifier"
            ),
            perception_query=target_res.perception_query or query,
        )

    if expr.spatial_reference is not None:
        ref_res = resolve_reference(expr.spatial_reference, graph, config)
        if not ref_res.resolved or len(ref_res.object_ids) != 1:
            return ReferenceResolution(
                ref_id=expr.ref_id,
                role=expr.role,
                phrase=expr.phrase,
                status=("AMBIGUOUS" if ref_res.status == "AMBIGUOUS" else "NOT_FOUND"),
                candidate_ids=list(ref_res.candidate_ids or ref_res.object_ids),
                reason_code=f"SPATIAL_REFERENCE_{ref_res.status}",
                message=(
                    f"spatial reference {expr.spatial_reference.phrase!r} could not be "
                    f"uniquely resolved: {ref_res.message}"
                ),
                perception_query=ref_res.perception_query or query,
            )
        spatial_ref_id = ref_res.object_ids[0]
    else:
        spatial_ref_id = ""

    expected_color = normalize_color(expr.color)
    reliable: list[ObjectNodeModel] = []
    uncertain_nodes: list[ObjectNodeModel] = []
    uncertain_reason = ""
    for node in graph.objects:
        if not _matches_category(node, expr.category):
            continue
        if expr.designated and normalize_text(node.label) not in ("container", "bin"):
            continue
        color_ok, color_uncertain = _color_matches(node, expected_color)
        if expected_color is not None and not color_ok and not color_uncertain:
            continue
        if color_uncertain:
            uncertain_nodes.append(node)
            uncertain_reason = uncertain_reason or "UNCERTAIN_COLOR"
            continue
        if expr.spatial_reference is not None and expr.spatial_relation:
            asserted, uncertain = _relation_matches(
                graph, node.object_id, spatial_ref_id, expr.spatial_relation
            )
            if not asserted:
                if uncertain:
                    uncertain_nodes.append(node)
                    uncertain_reason = uncertain_reason or "UNCERTAIN_SPATIAL_RELATION"
                continue
        ok, reason = _is_reliable_node(node)
        if not ok:
            uncertain_nodes.append(node)
            uncertain_reason = uncertain_reason or reason
            continue
        reliable.append(node)

    reliable.sort(key=lambda item: item.object_id)
    uncertain_ids = sorted(
        {item.object_id for item in uncertain_nodes} - {item.object_id for item in reliable}
    )

    def _maybe_uncertain() -> ReferenceResolution:
        candidates = sorted({item.object_id for item in reliable} | set(uncertain_ids))
        if reliable:
            return ReferenceResolution(
                ref_id=expr.ref_id,
                role=expr.role,
                phrase=expr.phrase,
                status="UNCERTAIN",
                object_ids=[],
                candidate_ids=candidates,
                reason_code=uncertain_reason or "UNCERTAIN_OBSERVATION",
                message=(
                    "some matching observations are uncertain or unreliable; "
                    "request a fresh/targeted observation before acting"
                ),
                perception_query=query,
            )
        if uncertain_ids:
            return ReferenceResolution(
                ref_id=expr.ref_id,
                role=expr.role,
                phrase=expr.phrase,
                status="UNCERTAIN",
                object_ids=[],
                candidate_ids=uncertain_ids,
                reason_code=uncertain_reason or "UNCERTAIN_OBSERVATION",
                message="matching observations are uncertain or unreliable",
                perception_query=query,
            )
        return ReferenceResolution(
            ref_id=expr.ref_id,
            role=expr.role,
            phrase=expr.phrase,
            status="NOT_FOUND",
            object_ids=[],
            candidate_ids=[],
            reason_code="NO_MATCH",
            message=f"no object in the scene matches {expr.phrase!r}",
            perception_query=query,
        )

    if expr.designated:
        # "the designated container": require a unique observed container.
        if uncertain_ids:
            return _maybe_uncertain()
        if len(reliable) == 0:
            return ReferenceResolution(
                ref_id=expr.ref_id,
                role=expr.role,
                phrase=expr.phrase,
                status="NOT_FOUND",
                reason_code="NO_DESIGNATED_CONTAINER",
                message="no observed container is available as the designated container",
                perception_query=query,
            )
        if len(reliable) == 1:
            return ReferenceResolution(
                ref_id=expr.ref_id,
                role=expr.role,
                phrase=expr.phrase,
                status="RESOLVED",
                object_ids=[reliable[0].object_id],
                reason_code="RESOLVED_DESIGNATED_CONTAINER",
                message=f"resolved unique designated container {reliable[0].object_id}",
                perception_query=query,
            )
        return ReferenceResolution(
            ref_id=expr.ref_id,
            role=expr.role,
            phrase=expr.phrase,
            status="AMBIGUOUS",
            candidate_ids=[item.object_id for item in reliable],
            reason_code="AMBIGUOUS_DESIGNATED_CONTAINER",
            message=(
                "multiple containers are present and none is uniquely designated; "
                "specify the container"
            ),
            perception_query=query,
        )

    quantifier = expr.quantifier
    if expr.size in ("smallest", "largest"):
        if uncertain_ids:
            return _maybe_uncertain()
        if not reliable:
            return ReferenceResolution(
                ref_id=expr.ref_id,
                role=expr.role,
                phrase=expr.phrase,
                status="NOT_FOUND",
                reason_code="NO_MATCH",
                message=f"no object matches {expr.phrase!r}",
                perception_query=query,
            )
        sized: list[tuple[float, str]] = []
        for node in reliable:
            size = [float(v) for v in node.size_m]
            if len(size) != 3 or any((not math.isfinite(v)) or v <= 0.0 for v in size):
                return ReferenceResolution(
                    ref_id=expr.ref_id,
                    role=expr.role,
                    phrase=expr.phrase,
                    status="UNCERTAIN",
                    candidate_ids=[item.object_id for item in reliable],
                    reason_code="INVALID_SIZE_GEOMETRY",
                    message="object size estimates are invalid; cannot rank deterministically",
                    perception_query=query,
                )
            sized.append((size[0] * size[1] * size[2], node.object_id))
        target = min(v for v, _ in sized) if expr.size == "smallest" else max(v for v, _ in sized)
        ties = [oid for v, oid in sized if abs(v - target) <= config.planning.size_tie_tolerance_m3]
        if len(ties) != 1:
            return ReferenceResolution(
                ref_id=expr.ref_id,
                role=expr.role,
                phrase=expr.phrase,
                status="AMBIGUOUS",
                candidate_ids=sorted(ties),
                reason_code="SIZE_TIE",
                message=f"multiple objects tie for {expr.size}; clarify the reference",
                perception_query=query,
            )
        return ReferenceResolution(
            ref_id=expr.ref_id,
            role=expr.role,
            phrase=expr.phrase,
            status="RESOLVED",
            object_ids=ties,
            reason_code=f"RESOLVED_{expr.size.upper()}",
            message=f"deterministically selected {expr.size} object by estimated volume",
            perception_query=query,
        )

    if quantifier == "all":
        if uncertain_ids:
            return _maybe_uncertain()
        if not reliable:
            return ReferenceResolution(
                ref_id=expr.ref_id,
                role=expr.role,
                phrase=expr.phrase,
                status="NOT_FOUND",
                reason_code="NO_MATCH",
                message=f"no objects match {expr.phrase!r}",
                perception_query=query,
            )
        return ReferenceResolution(
            ref_id=expr.ref_id,
            role=expr.role,
            phrase=expr.phrase,
            status="RESOLVED",
            object_ids=[item.object_id for item in reliable],
            reason_code="RESOLVED_ALL",
            message=f"resolved all {len(reliable)} matching objects",
            perception_query=query,
        )
    if quantifier in ("any", "one"):
        if reliable:
            selected = reliable[0].object_id
            return ReferenceResolution(
                ref_id=expr.ref_id,
                role=expr.role,
                phrase=expr.phrase,
                status="RESOLVED",
                object_ids=[selected],
                reason_code=f"RESOLVED_{quantifier.upper()}_DETERMINISTIC",
                message=(
                    f"explicit {quantifier} quantifier permits deterministic selection "
                    f"{selected} by stable object_id order"
                ),
                perception_query=query,
            )
        if uncertain_ids:
            return ReferenceResolution(
                ref_id=expr.ref_id,
                role=expr.role,
                phrase=expr.phrase,
                status="UNCERTAIN",
                candidate_ids=uncertain_ids,
                reason_code=uncertain_reason or "UNCERTAIN_OBSERVATION",
                message="no reliably observed candidate is available",
                perception_query=query,
            )
        return ReferenceResolution(
            ref_id=expr.ref_id,
            role=expr.role,
            phrase=expr.phrase,
            status="NOT_FOUND",
            reason_code="NO_MATCH",
            message=f"no object matches {expr.phrase!r}",
            perception_query=query,
        )
    if quantifier == "count":
        count = int(expr.count or 0)
        if uncertain_ids:
            return _maybe_uncertain()
        if len(reliable) == count and count > 0:
            return ReferenceResolution(
                ref_id=expr.ref_id,
                role=expr.role,
                phrase=expr.phrase,
                status="RESOLVED",
                object_ids=[item.object_id for item in reliable],
                reason_code="RESOLVED_COUNT",
                message=f"resolved exactly {count} matching objects",
                perception_query=query,
            )
        if len(reliable) > count:
            return ReferenceResolution(
                ref_id=expr.ref_id,
                role=expr.role,
                phrase=expr.phrase,
                status="AMBIGUOUS",
                candidate_ids=[item.object_id for item in reliable],
                reason_code="AMBIGUOUS_COUNT",
                message=(
                    f"{len(reliable)} objects match but {count} were requested; clarify "
                    "which objects are intended"
                ),
                perception_query=query,
            )
        return ReferenceResolution(
            ref_id=expr.ref_id,
            role=expr.role,
            phrase=expr.phrase,
            status="NOT_FOUND",
            reason_code="INSUFFICIENT_MATCHES",
            message=(
                f"{len(reliable)} objects match but {count} were requested; "
                "request a fresh observation or clarify"
            ),
            perception_query=query,
        )
    # unique / default
    if reliable and not uncertain_ids:
        if len(reliable) == 1:
            return ReferenceResolution(
                ref_id=expr.ref_id,
                role=expr.role,
                phrase=expr.phrase,
                status="RESOLVED",
                object_ids=[reliable[0].object_id],
                reason_code="RESOLVED_UNIQUE",
                message=f"resolved unique object {reliable[0].object_id}",
                perception_query=query,
            )
        return ReferenceResolution(
            ref_id=expr.ref_id,
            role=expr.role,
            phrase=expr.phrase,
            status="AMBIGUOUS",
            candidate_ids=[item.object_id for item in reliable],
            reason_code="MULTIPLE_MATCHES",
            message=(
                f"{len(reliable)} objects match {expr.phrase!r}; "
                "add a distinguishing attribute or explicit quantifier"
            ),
            perception_query=query,
        )
    if uncertain_ids:
        return _maybe_uncertain()
    return ReferenceResolution(
        ref_id=expr.ref_id,
        role=expr.role,
        phrase=expr.phrase,
        status="NOT_FOUND",
        reason_code="NO_MATCH",
        message=f"no object in the scene matches {expr.phrase!r}",
        perception_query=query,
    )
