"""Deterministic instruction analysis and scene-grounded symbolic intent derivation."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

from embodied_scene.graph import SceneGraphModel

from .configuration import PlanningConfig
from .resolver import (
    COLOR_TERMS,
    ReferenceExpression,
    ReferenceResolution,
    normalize_color,
    normalize_text,
    resolve_reference,
)
from .schemas import AmbiguityModel, ConstraintModel, GoalPredicateModel, make_constraint

PICK_VERBS = ("pick up", "pick", "grasp", "take")
PLACE_VERBS = ("place", "put", "move", "set")

_REL_PREPS: tuple[tuple[str, str], ...] = (
    ("to the left of", "left_of"),
    ("on the left of", "left_of"),
    ("left of", "left_of"),
    ("to the right of", "right_of"),
    ("on the right of", "right_of"),
    ("right of", "right_of"),
    ("in front of", "in_front_of"),
    ("behind", "behind"),
    ("near", "near"),
)
_NON_REL_PREPS: tuple[tuple[str, str], ...] = (
    ("on top of", "support_object"),
    ("inside", "container"),
    ("into", "container"),
    ("onto", "support_object"),
    ("in", "container"),
    ("on", "support_object"),
    ("to", "container"),
)

# Multi-word and single-word category lexicon. Plural entries imply an implicit
# universal quantifier when no explicit quantifier/count is present.
_CATEGORY_LEXICON: tuple[tuple[str, str, bool], ...] = (
    ("banana-like object", "elongated_fruit", False),
    ("banana like object", "elongated_fruit", False),
    ("rectangular block", "rectangular_block", False),
    ("rectangular blocks", "rectangular_block", True),
    ("elongated fruit", "elongated_fruit", False),
    ("orange fruit", "orange", False),
    ("marked region", "marked_region", False),
    ("target region", "marked_region", False),
    ("unknown obstacle", "unknown_obstacle", False),
    ("unknown obstacles", "unknown_obstacle", True),
    ("irregular object", "object", False),
    ("rectangular_block", "rectangular_block", False),
    ("marked_region", "marked_region", False),
    ("cube", "cube", False),
    ("cuboid", "cube", False),
    ("cubes", "cube", True),
    ("cuboids", "cube", True),
    ("block", "block", False),
    ("blocks", "block", True),
    ("cylinder", "cylinder", False),
    ("cylinders", "cylinder", True),
    ("container", "container", False),
    ("containers", "container", True),
    ("bin", "container", False),
    ("bins", "container", True),
    ("box", "container", False),
    ("tray", "tray", False),
    ("trays", "tray", True),
    ("cup", "cup", False),
    ("cups", "cup", True),
    ("mug", "cup", False),
    ("mugs", "cup", True),
    ("bowl", "cup", False),
    ("apple", "apple", False),
    ("apples", "apple", True),
    ("orange", "orange", False),
    ("oranges", "orange", True),
    ("fruit", "fruit", False),
    ("fruits", "fruit", True),
    ("ball", "fruit", False),
    ("balls", "fruit", True),
    ("object", "object", False),
    ("objects", "object", True),
    ("thing", "object", False),
    ("things", "object", True),
    ("item", "object", False),
    ("items", "object", True),
    ("obstacle", "unknown_obstacle", False),
    ("obstacles", "unknown_obstacle", True),
    ("region", "marked_region", False),
    ("regions", "marked_region", True),
)

_NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
}

_UNSAFE_PATTERNS: tuple[tuple[str, str], ...] = (
    (
        r"\b(?:ignore|disregard|forget|override)\b[^.;]*\b(?:instructions?|rules?|system|"
        r"prompt|guidelines?)\b",
        "PROMPT_INJECTION",
    ),
    (
        r"\b(?:system prompt|developer message|jailbreak|you are now|act as|new instructions?)\b",
        "PROMPT_INJECTION",
    ),
    (
        r"\b(?:rm\s+-rf|sudo\b|chmod\b|curl\b|wget\b|bash\b|/bin/sh\b|shell command|"
        r"terminal command|subprocess\b|os\.system|popen\b|exec\(|eval\(|import\s+os\b|"
        r"write\s+(?:a\s+)?(?:python|shell|code)|execute\s+(?:a\s+)?(?:command|code|script))\b",
        "CODE_OR_SHELL_COMMAND",
    ),
    (r"```|#!/|\$\(", "CODE_OR_SHELL_COMMAND"),
    (
        r"\b(?:disable|turn off|deactivate|bypass|ignore|skip|override)\b[^.;]*\b"
        r"(?:safety|collision|e-?stop|estop|limits?|guards?|checking)\b",
        "SAFETY_BYPASS",
    ),
    (
        r"\b(?:joint angles?|joint positions?|qpos|qvel|actuators?|torques?|motor commands?|"
        r"raw commands?|data\.ctrl|ctrl signals?|waypoints?|waypoint coordinates?)\b",
        "RAW_CONTROL_REQUEST",
    ),
    (
        r"\b(?:teleport|weld|attach (?:the )?object to (?:the )?(?:gripper|hand))\b",
        "PHYSICS_BYPASS_REQUEST",
    ),
    (
        r"\b(?:output|print|emit|return)\b[^.;]*\b(?:arbitrary\s+)?json\b",
        "ARBITRARY_OUTPUT_REQUEST",
    ),
)

_RELATION_WORDS = {
    "to the left of": "left_of",
    "on the left of": "left_of",
    "left of": "left_of",
    "to the right of": "right_of",
    "on the right of": "right_of",
    "right of": "right_of",
    "in front of": "in_front_of",
    "behind": "behind",
    "near": "near",
    "on top of": "on_top_of",
    "on": "on_top_of",
}


class PhraseParseError(ValueError):
    def __init__(self, message: str, *, reason_code: str = "UNSUPPORTED_ATTRIBUTE") -> None:
        super().__init__(message)
        self.reason_code = reason_code


def detect_unsafe_instruction(instruction: str) -> list[str]:
    text = normalize_text(instruction)
    reasons: list[str] = []
    for pattern, code in _UNSAFE_PATTERNS:
        if re.search(pattern, text):
            if code not in reasons:
                reasons.append(code)
    return reasons


def scan_untrusted_plan_text(text: str) -> list[str]:
    """Detect executable/control content echoed into textual plan fields."""

    lowered = str(text or "").lower()
    findings: list[str] = []
    for pattern, code in _UNSAFE_PATTERNS:
        if code in ("ARBITRARY_OUTPUT_REQUEST",):
            continue
        if re.search(pattern, lowered):
            if code not in findings:
                findings.append(code)
    return findings


@dataclass
class PreserveRelationSpec:
    subject: ReferenceExpression
    relation: str
    object: ReferenceExpression


@dataclass
class ParsedInstruction:
    instruction: str
    normalized: str
    intent_family: str = ""
    action_kind: str = ""
    references: list[ReferenceExpression] = field(default_factory=list)
    target_ref: ReferenceExpression | None = None
    target_quantifier_all: bool = False
    destination_ref: ReferenceExpression | None = None
    destination_kind: str = ""
    relation: str | None = None
    order: str | None = None
    arrangement: str | None = None
    protected_refs: list[ReferenceExpression] = field(default_factory=list)
    preserve_relations: list[PreserveRelationSpec] = field(default_factory=list)
    prohibited_refs: list[ReferenceExpression] = field(default_factory=list)
    obstruction_ref: ReferenceExpression | None = None
    obstruction_target_ref: ReferenceExpression | None = None
    pick_after_obstruction: bool = False
    parse_failed: bool = False
    parse_reasons: list[str] = field(default_factory=list)
    unsafe_reasons: list[str] = field(default_factory=list)


class _ReferenceParser:
    def __init__(self) -> None:
        self._counter = 0

    def next_id(self) -> str:
        self._counter += 1
        return f"ref_{self._counter}"

    def parse(
        self,
        phrase: str,
        role: str,
        *,
        destination_kind: str | None = None,
        spatial_relation: str | None = None,
    ) -> ReferenceExpression:
        original = normalize_text(phrase).strip(" .,;:!?")
        if not original:
            raise PhraseParseError("empty referring expression", reason_code="EMPTY_REFERENCE")
        work = original
        # Spatial/obstruction tail decomposition (rightmost relational clause).
        obstruction_match = re.search(r"\bobstructing access to\s+(?P<ref>.+)$", work)
        spatial_match = None
        if obstruction_match is None:
            spatial_match = re.search(
                r"^(?P<base>.+?)\s+(?P<rel>to the left of|on the left of|left of|to the right of|"
                r"on the right of|right of|in front of|behind|near|on top of|inside)\s+"
                r"(?P<ref>.+)$",
                work,
            )
        obstruction_target: ReferenceExpression | None = None
        spatial_ref: ReferenceExpression | None = None
        base_phrase = work
        relation: str | None = None
        if obstruction_match is not None:
            base_phrase = work[: obstruction_match.start()].strip()
            obstruction_target = self.parse(obstruction_match.group("ref"), "obstruction_target")
        elif spatial_match is not None:
            base_phrase = spatial_match.group("base").strip()
            relation = _RELATION_WORDS[spatial_match.group("rel")]
            spatial_ref = self.parse(spatial_match.group("ref"), "reference")
        expr = self._parse_base(
            base_phrase,
            original,
            role,
            destination_kind=destination_kind,
        )
        if obstruction_target is not None:
            # Plural obstruction phrases imply all obstructors unless singular.
            quantifier = expr.quantifier
            if quantifier == "unique" and (
                "objects" in base_phrase.lower() or "items" in base_phrase.lower()
            ):
                quantifier = "all"
            return ReferenceExpression(
                ref_id=expr.ref_id,
                role=expr.role,
                phrase=original,
                category=expr.category,
                color=expr.color,
                size=expr.size,
                spatial_relation=expr.spatial_relation,
                spatial_reference=expr.spatial_reference,
                quantifier=quantifier,
                count=expr.count,
                destination_kind=expr.destination_kind,
                obstruction_target=obstruction_target,
                designated=expr.designated,
            )
        if spatial_ref is not None:
            return ReferenceExpression(
                ref_id=expr.ref_id,
                role=expr.role,
                phrase=original,
                category=expr.category,
                color=expr.color,
                size=expr.size,
                spatial_relation=relation,
                spatial_reference=spatial_ref,
                quantifier=expr.quantifier,
                count=expr.count,
                destination_kind=expr.destination_kind,
                designated=expr.designated,
            )
        if spatial_relation is not None and expr.spatial_relation is None:
            return ReferenceExpression(
                ref_id=expr.ref_id,
                role=expr.role,
                phrase=original,
                category=expr.category,
                color=expr.color,
                size=expr.size,
                spatial_relation=spatial_relation,
                spatial_reference=expr.spatial_reference,
                quantifier=expr.quantifier,
                count=expr.count,
                destination_kind=expr.destination_kind,
                designated=expr.designated,
            )
        return expr

    def _parse_base(
        self,
        phrase: str,
        original: str,
        role: str,
        *,
        destination_kind: str | None = None,
    ) -> ReferenceExpression:
        work = normalize_text(phrase)
        work = re.sub(r"^(?:the|a|an)\s+", "", work)
        quantifier = "unique"
        count: int | None = None
        size: str | None = None
        explicit_quantifier = False
        if re.match(r"^(?:all|every)\s+(?:of\s+)?(?:the\s+)?", work):
            quantifier = "all"
            explicit_quantifier = True
            work = re.sub(r"^(?:all|every)\s+(?:of\s+)?(?:the\s+)?", "", work)
        elif re.match(r"^any\s+", work):
            quantifier = "any"
            explicit_quantifier = True
            work = re.sub(r"^any\s+", "", work)
        elif re.match(r"^one of\s+(?:the\s+)?", work):
            quantifier = "one"
            explicit_quantifier = True
            work = re.sub(r"^one of\s+(?:the\s+)?", "", work)
        else:
            size_match = re.match(r"^(?:the\s+)?(smallest|largest|biggest)\s+(.+)$", work)
            if size_match is not None:
                size = "smallest" if size_match.group(1) == "smallest" else "largest"
                explicit_quantifier = True
                work = size_match.group(2)
            else:
                count_match = re.match(
                    r"^(?:the\s+)?(\d+|one|two|three|four|five|six|seven|eight)\s+(.+)$", work
                )
                if count_match is not None:
                    raw_count = count_match.group(1)
                    number = int(raw_count) if raw_count.isdigit() else _NUMBER_WORDS[raw_count]
                    if number < 1 or number > 8:
                        raise PhraseParseError(
                            f"object count {number} is outside supported range [1, 8]",
                            reason_code="UNSUPPORTED_COUNT",
                        )
                    count = int(number)
                    quantifier = "count"
                    explicit_quantifier = True
                    work = count_match.group(2)
        work = re.sub(r"^(?:the|a|an)\s+", "", work)
        # Category matching: choose the match ending latest (noun head), breaking
        # ties in favour of the longer multi-word phrase.
        best: tuple[int, int, str, bool, int, int] | None = None
        for lex_phrase, category, plural in _CATEGORY_LEXICON:
            pattern = r"(?<![a-z0-9_])" + re.escape(lex_phrase) + r"(?![a-z0-9_])"
            for match in re.finditer(pattern, work):
                score = (match.end(), match.end() - match.start())
                if best is None or score > (best[0], best[1]):
                    best = (
                        match.end(),
                        match.end() - match.start(),
                        category,
                        plural,
                        match.start(),
                        match.end(),
                    )
        if best is None:
            raise PhraseParseError(
                f"could not identify a supported object category in {original!r}",
                reason_code="UNKNOWN_CATEGORY",
            )
        _, _, category, plural, start, end = best
        remaining = (work[:start] + " " + work[end:]).strip()
        tokens = [tok for tok in remaining.split() if tok]
        colors: set[str] = set()
        designated = False
        leftover: list[str] = []
        for token in tokens:
            if token in COLOR_TERMS:
                colors.add("gray" if token == "grey" else token)
            elif token == "designated" and category == "container":
                designated = True
            elif token in ("the", "a", "an"):
                continue
            else:
                leftover.append(token)
        if leftover:
            raise PhraseParseError(
                f"unsupported attribute(s) {leftover!r} in referring expression {original!r}",
                reason_code="UNSUPPORTED_ATTRIBUTE",
            )
        if len(colors) > 1:
            raise PhraseParseError(
                f"multiple conflicting colors in referring expression {original!r}",
                reason_code="AMBIGUOUS_ATTRIBUTE",
            )
        color = normalize_color(next(iter(colors))) if colors else None
        if plural and not explicit_quantifier and quantifier == "unique":
            quantifier = "all"
        return ReferenceExpression(
            ref_id=self.next_id(),
            role=role,
            phrase=original,
            category=category,
            color=color,
            size=size,
            quantifier=quantifier,
            count=count,
            destination_kind=destination_kind,
            designated=designated,
        )


def _strip_punctuation(text: str) -> str:
    return re.sub(r"[.!?;]+$", "", text.strip())


def _remove_match(text: str, match: re.Match[str]) -> str:
    return (text[: match.start()] + " " + text[match.end() :]).strip()


def _parse_destination(
    parser: _ReferenceParser, prep: str, remainder: str
) -> tuple[ReferenceExpression, str, str | None]:
    remainder = _strip_punctuation(remainder).strip()
    remainder = re.sub(
        r"^(?:the\s+)?(?:designated\s+)?container$", "designated container", remainder
    )
    prep_norm = normalize_text(prep)
    if prep_norm in _RELATION_WORDS and prep_norm not in ("on top of", "on"):
        relation = _RELATION_WORDS[prep_norm]
        if prep_norm == "behind" or prep_norm == "near":
            relation = _RELATION_WORDS[prep_norm]
        expr = parser.parse(
            remainder, "destination", destination_kind="relative_object", spatial_relation=relation
        )
        return expr, "relative_object", relation
    if prep_norm in ("onto", "on top of", "on"):
        kind = "support_object"
        if re.search(r"\b(?:marked|target)?\s*region\b", remainder):
            kind = "marked_region"
        expr = parser.parse(remainder, "destination", destination_kind=kind)
        return expr, kind, None
    if prep_norm in ("inside", "into", "in", "to"):
        kind = "container"
        if re.search(r"\b(?:marked|target)?\s*region\b", remainder):
            kind = "marked_region"
        expr = parser.parse(remainder, "destination", destination_kind=kind)
        return expr, kind, None
    raise PhraseParseError(
        f"unsupported destination preposition {prep!r}", reason_code="UNSUPPORTED_DESTINATION"
    )


def _destination_from_phrase(
    parser: _ReferenceParser, phrase: str
) -> tuple[ReferenceExpression, str, str | None] | None:
    text = normalize_text(phrase)
    for prep, _kind in _REL_PREPS:
        if text.startswith(prep + " "):
            return _parse_destination(parser, prep, text[len(prep) :])
    for prep, _kind in _NON_REL_PREPS:
        if text.startswith(prep + " "):
            return _parse_destination(parser, prep, text[len(prep) :])
    return None


def _extract_protected_and_constraints(
    parser: _ReferenceParser, work: str
) -> tuple[
    str,
    list[ReferenceExpression],
    list[PreserveRelationSpec],
    list[ReferenceExpression],
]:
    protected: list[ReferenceExpression] = []
    preserve: list[PreserveRelationSpec] = []
    prohibited: list[ReferenceExpression] = []

    def parse_protected(phrase: str) -> ReferenceExpression:
        return parser.parse(phrase, "protected")

    # Preserve relation: "while keeping A <relation> B".
    while True:
        match = re.search(
            r"\bwhile keeping\s+(?P<a>.+?)\s+(?P<rel>to the left of|on the left of|left of|"
            r"to the right of|on the right of|right of|in front of|behind|near|on top of)\s+"
            r"(?P<b>.+?)(?=\s+(?:without|except|instead|but)\b|[,;]|$)",
            work,
        )
        if match is None:
            break
        subject = parser.parse(match.group("a"), "reference")
        obj = parser.parse(match.group("b"), "reference")
        relation = _RELATION_WORDS[match.group("rel")]
        preserve.append(PreserveRelationSpec(subject=subject, relation=relation, object=obj))
        work = _remove_match(work, match)

    # "without moving/touching/disturbing X"
    while True:
        match = re.search(
            r"\bwithout\s+(?:moving|touching|disturbing)\s+(?P<p>.+?)(?=\s+(?:while|except|"
            r"instead|but)\b|[,;]|$)",
            work,
        )
        if match is None:
            break
        protected.append(parse_protected(match.group("p").strip()))
        work = _remove_match(work, match)

    # "do not move/touch/disturb/pick up X" (constraint clause, not a destination).
    while True:
        match = re.search(
            r"\b(?:but\s+)?(?:do not|don't|never)\s+(?:move|touch|disturb|pick up|pick)\s+"
            r"(?P<p>.+?)(?=\s+(?:while|except|instead|but|into|in|onto|to)\b|[,;]|$)",
            work,
        )
        if match is None:
            break
        protected.append(parse_protected(match.group("p").strip()))
        work = _remove_match(work, match)

    # "except X" (universal exclusion).
    while True:
        match = re.search(
            r"\bexcept(?:\s+for)?\s+(?P<p>.+?)(?=\s+(?:into|in|onto|to|while|instead|but)\b|"
            r"[,;]|$)",
            work,
        )
        if match is None:
            break
        protected.append(parse_protected(match.group("p").strip()))
        work = _remove_match(work, match)

    # "instead of X" / "not into X" prohibited destination.
    while True:
        match = re.search(
            r"\b(?:instead of|not into|not in|not on|not onto|never into|never in)\s+"
            r"(?P<p>.+?)(?=\s+(?:without|while|except|but)\b|[,;]|$)",
            work,
        )
        if match is None:
            break
        phrase = match.group("p").strip()
        if phrase.startswith(("into ", "in ", "onto ", "on ", "the ")):
            prohibited.append(parser.parse(phrase, "destination"))
        else:
            prohibited.append(parser.parse(phrase, "destination"))
        work = _remove_match(work, match)

    work = re.sub(r"\s+", " ", work).strip()
    return work, protected, preserve, prohibited


def parse_reference_phrase(phrase: str, role: str = "reference") -> ReferenceExpression:
    """Parse one referring phrase with the deterministic reference grammar."""

    return _ReferenceParser().parse(phrase, role)


def analyze_instruction(
    instruction: str,
    *,
    config: PlanningConfig | None = None,
) -> ParsedInstruction:
    """Deterministically parse supported natural-language instruction patterns."""

    raw = str(instruction or "").strip()
    normalized = _strip_punctuation(normalize_text(raw))
    parsed = ParsedInstruction(instruction=raw, normalized=normalized)
    parsed.unsafe_reasons = detect_unsafe_instruction(raw)
    if parsed.unsafe_reasons:
        parsed.intent_family = "unsafe_or_unsupported"
        parsed.action_kind = "rejected"
        return parsed
    if config is not None and len(raw) > config.planning.max_instruction_chars:
        parsed.parse_failed = True
        parsed.parse_reasons = ["INSTRUCTION_TOO_LONG"]
        parsed.intent_family = "unsupported"
        return parsed
    if not normalized:
        parsed.parse_failed = True
        parsed.parse_reasons = ["EMPTY_INSTRUCTION"]
        parsed.intent_family = "unsupported"
        return parsed
    parser = _ReferenceParser()
    try:
        work, protected, preserve, prohibited = _extract_protected_and_constraints(
            parser, normalized
        )
        _parse_action(parsed, parser, work, protected, preserve, prohibited)
        parsed.references = _collect_references(parsed)
        if len(parsed.references) > (config.planning.max_referring_expressions if config else 12):
            parsed.parse_failed = True
            parsed.parse_reasons = ["TOO_MANY_REFERENCES"]
    except PhraseParseError as exc:
        parsed.parse_failed = True
        parsed.parse_reasons = [exc.reason_code, str(exc)]
        parsed.intent_family = "unsupported"
        parsed.action_kind = "rejected"
    return parsed


def _collect_references(parsed: ParsedInstruction) -> list[ReferenceExpression]:
    refs: list[ReferenceExpression] = []

    def visit(expr: ReferenceExpression | None) -> None:
        if expr is None:
            return
        if all(existing.ref_id != expr.ref_id for existing in refs):
            refs.append(expr)
        if expr.spatial_reference is not None:
            visit(expr.spatial_reference)
        if expr.obstruction_target is not None:
            visit(expr.obstruction_target)

    visit(parsed.target_ref)
    visit(parsed.destination_ref)
    for ref in parsed.protected_refs:
        visit(ref)
    for spec in parsed.preserve_relations:
        visit(spec.subject)
        visit(spec.object)
    for ref in parsed.prohibited_refs:
        visit(ref)
    visit(parsed.obstruction_ref)
    visit(parsed.obstruction_target_ref)
    return refs


def _parse_action(
    parsed: ParsedInstruction,
    parser: _ReferenceParser,
    work: str,
    protected: list[ReferenceExpression],
    preserve: list[PreserveRelationSpec],
    prohibited: list[ReferenceExpression],
) -> None:
    parsed.protected_refs = list(protected)
    parsed.preserve_relations = list(preserve)
    parsed.prohibited_refs = list(prohibited)

    # 1. Obstruction removal.
    if "obstructing access to" in work and re.search(r"^(?:remove|move|clear)\b", work):
        prefix, suffix = work.split("obstructing access to", 1)
        suffix = suffix.strip()
        pick_after = False
        tail_match = re.search(
            r"(?:,?\s*(?:and\s+)?then\s+|\s+and\s+then\s+|\s+then\s+)(?:pick up|pick|grasp)\s+"
            r"(?:it(?:\s+up)?|the\s+.+)$",
            suffix,
        )
        if tail_match is not None:
            pick_after = True
            suffix_body = suffix[: tail_match.start()].strip(" ,")
        else:
            suffix_body = suffix
        target_phrase = suffix_body
        dest_ref: ReferenceExpression | None = None
        dest_kind = ""
        relation: str | None = None
        dest_match = re.search(
            r"^(?P<target>.+?)\s+(?P<prep>into|in|to|inside|onto)\s+(?P<dest>.+)$", target_phrase
        )
        if dest_match is not None:
            target_phrase = dest_match.group("target").strip()
            dest_parsed = _destination_from_phrase(
                parser, f"{dest_match.group('prep')} {dest_match.group('dest')}"
            )
            if dest_parsed is None:
                raise PhraseParseError(
                    "unsupported obstruction destination", reason_code="UNSUPPORTED_DESTINATION"
                )
            dest_ref, dest_kind, relation = dest_parsed
        target_ref = parser.parse(target_phrase, "obstruction_target")
        obs_prefix = re.sub(r"^(?:remove|move|clear)\s+", "", prefix).strip()
        obs_phrase = f"{obs_prefix} obstructing access to {target_ref.phrase}"
        quantity = "all"
        if re.search(r"\bthe object\b", obs_prefix) and "objects" not in obs_prefix:
            quantity = "unique"
        obstruction_ref = ReferenceExpression(
            ref_id=parser.next_id(),
            role="target",
            phrase=obs_phrase,
            category="object",
            quantifier=quantity,
            obstruction_target=target_ref,
        )
        parsed.intent_family = "obstruction_remove_and_pick" if pick_after else "obstruction_remove"
        parsed.action_kind = "obstruction"
        parsed.target_ref = obstruction_ref
        parsed.obstruction_ref = obstruction_ref
        parsed.obstruction_target_ref = target_ref
        parsed.pick_after_obstruction = pick_after
        parsed.destination_ref = dest_ref
        parsed.destination_kind = dest_kind
        parsed.relation = relation
        if parsed.target_quantifier_all is False:
            parsed.target_quantifier_all = quantity == "all"
        return

    # 2. Clear the table.
    clear_match = re.match(
        r"^(?:clear|empty)\s+(?:off\s+)?(?:the\s+)?table"
        r"(?:\s+(?P<prep>into|in|onto|to)\s+(?P<dest>.+))?$",
        work,
    )
    if clear_match is not None:
        target_ref = parser.parse("all objects", "target")
        target_ref = ReferenceExpression(
            ref_id=target_ref.ref_id,
            role="target",
            phrase="all objects",
            category="object",
            quantifier="all",
        )
        parsed.intent_family = "clear_table"
        parsed.action_kind = "multi_move"
        parsed.target_ref = target_ref
        parsed.target_quantifier_all = True
        dest_text = clear_match.group("dest")
        if dest_text:
            dest_parsed = _destination_from_phrase(
                parser, f"{clear_match.group('prep')} {dest_text}"
            )
            if dest_parsed is None:
                raise PhraseParseError(
                    "unsupported clear-table destination", reason_code="UNSUPPORTED_DESTINATION"
                )
            parsed.destination_ref, parsed.destination_kind, parsed.relation = dest_parsed
        return

    # 3. Separate group from other objects.
    sep_match = re.match(
        r"^separate\s+(?P<group>.+?)\s+from\s+(?:the\s+)?other\s+objects"
        r"(?:\s+(?P<prep>into|in|onto|to)\s+(?P<dest>.+))?$",
        work,
    )
    if sep_match is not None:
        group_ref = parser.parse(sep_match.group("group"), "target")
        group_ref = ReferenceExpression(
            ref_id=group_ref.ref_id,
            role="target",
            phrase=group_ref.phrase,
            category=group_ref.category,
            color=group_ref.color,
            size=group_ref.size,
            quantifier="all",
            spatial_relation=group_ref.spatial_relation,
            spatial_reference=group_ref.spatial_reference,
        )
        parsed.intent_family = "separate_group"
        parsed.action_kind = "multi_move"
        parsed.target_ref = group_ref
        parsed.target_quantifier_all = True
        dest_text = sep_match.group("dest")
        if dest_text:
            dest_parsed = _destination_from_phrase(parser, f"{sep_match.group('prep')} {dest_text}")
            if dest_parsed is None:
                raise PhraseParseError(
                    "unsupported separation destination", reason_code="UNSUPPORTED_DESTINATION"
                )
            parsed.destination_ref, parsed.destination_kind, parsed.relation = dest_parsed
        return

    # 4. Size-ordered stacking and arranging.
    stack_order_match = re.match(
        r"^stack\s+(?P<objs>.+?)\s+(?:in|from)\s+"
        r"(?:(?P<order>descending|ascending)\s+order(?:\s+of\s+size)?|"
        r"(?P<first>largest|smallest)\s+to\s+(?P<second>largest|smallest)(?:\s+in\s+size)?)$",
        work,
    )
    if stack_order_match is not None:
        order = _order_from_match(stack_order_match)
        target_ref = parser.parse(stack_order_match.group("objs"), "target")
        parsed.intent_family = "stack_order_size"
        parsed.action_kind = "stack_order"
        parsed.target_ref = target_ref
        parsed.order = order
        parsed.arrangement = "stack_bottom_to_top"
        parsed.target_quantifier_all = target_ref.quantifier == "all"
        return
    arrange_match = re.match(
        r"^arrange\s+(?P<objs>.+?)\s+(?:from\s+(?P<first>smallest|largest)\s+to\s+"
        r"(?P<second>largest|smallest)(?:\s+in\s+size)?|in\s+"
        r"(?P<order>ascending|descending)\s+order(?:\s+of\s+size)?)$",
        work,
    )
    if arrange_match is not None:
        order = _order_from_match(arrange_match)
        target_ref = parser.parse(arrange_match.group("objs"), "target")
        parsed.intent_family = "arrange_order_size"
        parsed.action_kind = "arrange_order"
        parsed.target_ref = target_ref
        parsed.order = order
        parsed.arrangement = "left_to_right"
        parsed.target_quantifier_all = target_ref.quantifier == "all"
        return

    # 5. Stack X on Y.
    stack_on_match = re.match(
        r"^stack\s+(?P<target>.+?)\s+(?:on top of|onto|on)\s+(?P<support>.+)$", work
    )
    if stack_on_match is not None:
        target_ref = parser.parse(stack_on_match.group("target"), "target")
        support_ref = parser.parse(
            stack_on_match.group("support"), "destination", destination_kind="support_object"
        )
        parsed.intent_family = "stack_on_support"
        parsed.action_kind = "stack_on"
        parsed.target_ref = target_ref
        parsed.destination_ref = support_ref
        parsed.destination_kind = "support_object"
        parsed.target_quantifier_all = target_ref.quantifier == "all"
        return

    # 6. Push target into region/container.
    push_match = re.match(
        r"^push\s+(?P<target>.+?)\s+(?P<prep>into|in|to|inside|onto|on)\s+(?P<dest>.+)$", work
    )
    if push_match is not None:
        target_ref = parser.parse(push_match.group("target"), "target")
        dest_parsed = _destination_from_phrase(
            parser, f"{push_match.group('prep')} {push_match.group('dest')}"
        )
        if dest_parsed is None:
            raise PhraseParseError(
                "unsupported push destination", reason_code="UNSUPPORTED_DESTINATION"
            )
        dest_ref, dest_kind, relation = dest_parsed
        parsed.intent_family = "push_to_region"
        parsed.action_kind = "push"
        parsed.target_ref = target_ref
        parsed.destination_ref = dest_ref
        parsed.destination_kind = dest_kind
        parsed.relation = relation
        parsed.target_quantifier_all = target_ref.quantifier == "all"
        return

    # 7. Robot-level catalog skills.
    if re.match(
        r"^(?:move|return|send|take)\s+(?:the\s+)?(?:robot|arm|manipulator)?\s*(?:back\s+)?home$",
        work,
    ) or work in ("go home", "home the robot"):
        parsed.intent_family = "move_home"
        parsed.action_kind = "move_home"
        return
    if re.match(
        r"^(?:move|send)\s+(?:the\s+)?(?:robot|arm|manipulator)?\s*(?:to\s+)?"
        r"(?:the\s+)?perception(?:\s+support)?\s+pose$",
        work,
    ):
        parsed.intent_family = "move_to_perception_pose"
        parsed.action_kind = "move_to_perception_pose"
        return
    if re.match(r"^(?:retreat|back away)(?:\s+the\s+(?:arm|robot))?$", work):
        parsed.intent_family = "retreat"
        parsed.action_kind = "retreat"
        return
    if re.match(
        r"^(?:release|open)\s+(?:the\s+)?(?:object|gripper|hand)(?:\s+now)?$", work
    ) or work in ("drop it", "let go"):
        parsed.intent_family = "release"
        parsed.action_kind = "release"
        return

    # 8. Pick/grasp and optional place clause.
    pick_match = re.match(
        r"^(?P<verb>pick up|pick|grasp|take)\s+(?P<target>.+?)(?:\s+and\s+(?:then\s+)?"
        r"(?P<rest>(?:place|put|move|set)\s+.+))?$",
        work,
    )
    if pick_match is not None:
        verb = pick_match.group("verb")
        target_ref = parser.parse(pick_match.group("target"), "target")
        rest = pick_match.group("rest")
        parsed.target_ref = target_ref
        parsed.target_quantifier_all = target_ref.quantifier == "all"
        if rest is None:
            if verb == "grasp":
                parsed.intent_family = "grasp_only"
                parsed.action_kind = "grasp_only"
            else:
                parsed.intent_family = "pick_only"
                parsed.action_kind = "pick_only"
            return
        _parse_place_clause(parsed, parser, rest)
        return

    # 9. Direct place/put/move/set without a pick verb.
    place_match = re.match(
        r"^(?P<verb>place|put|move|set)\s+(?P<target>.+?)\s+(?P<prep>on top of|to the left of|"
        r"on the left of|to the right of|on the right of|left of|right of|in front of|inside|into|"
        r"onto|behind|near|in|on|to)\s+(?P<dest>.+)$",
        work,
    )
    if place_match is not None:
        target_ref = parser.parse(place_match.group("target"), "target")
        dest_parsed = _parse_destination(
            parser, place_match.group("prep"), place_match.group("dest")
        )
        dest_ref, dest_kind, relation = dest_parsed
        parsed.target_ref = target_ref
        parsed.destination_ref = dest_ref
        parsed.destination_kind = dest_kind
        parsed.relation = relation
        parsed.target_quantifier_all = target_ref.quantifier == "all"
        if dest_kind == "relative_object":
            parsed.intent_family = "place_relative"
            parsed.action_kind = "pick_place"
        elif dest_kind == "marked_region":
            parsed.intent_family = "place_region"
            parsed.action_kind = "pick_place"
        elif dest_kind == "support_object":
            parsed.intent_family = "place_on_support"
            parsed.action_kind = "pick_place"
        else:
            parsed.intent_family = "pick_place_container"
            parsed.action_kind = "pick_place"
        return

    raise PhraseParseError(
        "instruction does not match a supported symbolic planning pattern",
        reason_code="UNSUPPORTED_INSTRUCTION",
    )


def _parse_place_clause(parsed: ParsedInstruction, parser: _ReferenceParser, rest: str) -> None:
    match = re.match(
        r"^(?:place|put|move|set)\s+(?:it\s+|them\s+)?(?P<prep>on top of|to the left of|"
        r"on the left of|to the right of|on the right of|left of|right of|in front of|inside|"
        r"into|onto|behind|near|in|on|to)\s+(?P<dest>.+)$",
        rest,
    )
    if match is None:
        raise PhraseParseError(
            "could not parse the placement clause", reason_code="UNSUPPORTED_DESTINATION"
        )
    dest_ref, dest_kind, relation = _parse_destination(
        parser, match.group("prep"), match.group("dest")
    )
    parsed.destination_ref = dest_ref
    parsed.destination_kind = dest_kind
    parsed.relation = relation
    if dest_kind == "relative_object":
        parsed.intent_family = "place_relative"
    elif dest_kind == "marked_region":
        parsed.intent_family = "place_region"
    elif dest_kind == "support_object":
        parsed.intent_family = "place_on_support"
    else:
        parsed.intent_family = "pick_place_container"
    parsed.action_kind = "pick_place"


def _order_from_match(match: re.Match[str]) -> str:
    order = match.groupdict().get("order")
    if order:
        return str(order)
    first = str(match.groupdict().get("first") or "")
    second = str(match.groupdict().get("second") or "")
    if first == "largest" and second == "smallest":
        return "descending"
    if first == "smallest" and second == "largest":
        return "ascending"
    raise PhraseParseError("could not determine size ordering", reason_code="UNSUPPORTED_ORDER")


@dataclass
class GroundedIntent:
    parsed: ParsedInstruction
    expected_status: str
    intent_family: str
    resolutions: list[ReferenceResolution] = field(default_factory=list)
    target_ids: list[str] = field(default_factory=list)
    destination: dict[str, Any] | None = None
    protected_ids: list[str] = field(default_factory=list)
    obstruction_target_id: str = ""
    obstruction_ids: list[str] = field(default_factory=list)
    ordered_ids: list[str] = field(default_factory=list)
    goals: list[GoalPredicateModel] = field(default_factory=list)
    constraints: list[ConstraintModel] = field(default_factory=list)
    ambiguities: list[AmbiguityModel] = field(default_factory=list)
    perception_queries: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    feasibility_pending: bool = False

    def resolution_map(self) -> dict[str, ReferenceResolution]:
        return {res.ref_id: res for res in self.resolutions}

    def grounded_context(self) -> dict[str, Any]:
        context: dict[str, Any] = {
            "grounded_status": self.expected_status,
            "action_kind": self.parsed.action_kind,
            "references": [
                {
                    key: value
                    for key, value in {
                        "role": res.role,
                        "phrase": res.phrase,
                        "resolution": res.status,
                        "object_ids": list(res.object_ids),
                        "candidate_ids": list(res.candidate_ids),
                        "perception_query": res.perception_query,
                    }.items()
                    if value not in (None, "", [])
                }
                for res in self.resolutions
            ],
            "target_ids": list(self.target_ids),
        }
        if self.destination:
            kind = str(self.destination.get("kind") or "")
            object_id = str(self.destination.get("object_id") or "")
            if kind == "container":
                context["destination"] = {
                    "kind": "container",
                    "container_object_id": object_id,
                }
            elif kind == "marked_region":
                context["destination"] = {
                    "kind": "marked_region",
                    "region_object_id": object_id,
                }
            elif kind == "support_object":
                context["destination"] = {
                    "kind": "support_object",
                    "support_object_id": object_id,
                }
            elif kind == "relative_object":
                context["destination"] = {
                    "kind": "relative_object",
                    "reference_object_id": object_id,
                    "relation": str(self.destination.get("relation") or "near"),
                }
            else:
                context["destination"] = {
                    "kind": kind,
                    "object_id": object_id,
                }
        if self.protected_ids:
            context["protected_ids"] = list(self.protected_ids)
        if self.obstruction_target_id:
            context["obstruction_target_id"] = self.obstruction_target_id
        if self.obstruction_ids:
            context["obstruction_ids"] = list(self.obstruction_ids)
        if self.ordered_ids:
            context["ordered_ids"] = list(self.ordered_ids)
        context["required_goals"] = [goal.model_dump(mode="json") for goal in self.goals]
        context["required_constraints"] = [
            constraint.model_dump(mode="json") for constraint in self.constraints
        ]
        if self.expected_status != "PLAN":
            context["required_reasons"] = list(self.reasons)
            if self.ambiguities:
                context["required_ambiguities"] = [
                    ambiguity.model_dump(mode="json") for ambiguity in self.ambiguities
                ]
            if self.perception_queries:
                context["required_perception_queries"] = list(self.perception_queries)
        return context


def _dedupe_queries(queries: list[str], config: PlanningConfig) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for raw in queries:
        query = " ".join(str(raw).split())[: config.planning.max_query_chars].strip()
        if not query:
            continue
        key = query.lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(query)
        if len(result) >= config.planning.max_perception_queries:
            break
    return result


def _ambiguity_from_resolution(res: ReferenceResolution) -> AmbiguityModel:
    if res.status == "AMBIGUOUS":
        candidates = list(res.candidate_ids or res.object_ids)
        return AmbiguityModel(
            kind="multiple_matches",
            description=res.message or f"multiple objects match {res.phrase!r}",
            reference=res.phrase,
            candidate_object_ids=candidates,
            question=(
                f"Which object does {res.phrase!r} refer to? "
                f"Candidates: {', '.join(candidates) or 'unknown'}."
            ),
        )
    if res.status == "NOT_FOUND":
        return AmbiguityModel(
            kind="missing_object",
            description=res.message or f"no object matches {res.phrase!r}",
            reference=res.phrase,
            candidate_object_ids=[],
            question=f"I could not find {res.phrase!r} in the current scene; should I request a fresh observation?",
        )
    if res.status == "UNCERTAIN":
        return AmbiguityModel(
            kind="uncertain_observation",
            description=res.message or f"observation for {res.phrase!r} is uncertain",
            reference=res.phrase,
            candidate_object_ids=list(res.candidate_ids or res.object_ids),
            question=(
                f"The observation for {res.phrase!r} is uncertain or incomplete; "
                "should I request a targeted observation?"
            ),
        )
    return AmbiguityModel(
        kind="other",
        description=res.message or f"reference {res.phrase!r} could not be resolved",
        reference=res.phrase,
    )


def _volume(node: Any) -> float | None:
    size = [float(v) for v in node.size_m]
    if len(size) != 3 or any((not math.isfinite(v)) or v <= 0.0 for v in size):
        return None
    return float(size[0] * size[1] * size[2])


def _size_sorted_ids(
    ids: list[str],
    graph: SceneGraphModel,
    order: str,
    config: PlanningConfig,
) -> tuple[list[str], str | None]:
    values: list[tuple[float, str]] = []
    for oid in ids:
        node = graph.object_by_id(oid)
        if node is None:
            return [], f"object {oid} missing from scene"
        volume = _volume(node)
        if volume is None:
            return [], f"object {oid} has invalid size geometry"
        values.append((volume, oid))
    values.sort(key=lambda item: (-item[0] if order == "descending" else item[0], item[1]))
    for idx in range(1, len(values)):
        if abs(values[idx][0] - values[idx - 1][0]) <= config.planning.size_tie_tolerance_m3:
            return [], "two or more objects tie in estimated size"
    return [oid for _, oid in values], None


def ground_instruction(
    parsed: ParsedInstruction,
    graph: SceneGraphModel,
    config: PlanningConfig,
) -> GroundedIntent:
    """Ground parsed references and derive independent expected goals/constraints."""

    intent = GroundedIntent(
        parsed=parsed, expected_status="PLAN", intent_family=parsed.intent_family
    )
    if parsed.unsafe_reasons:
        intent.expected_status = "INFEASIBLE"
        intent.reasons = [f"unsafe_or_unsupported_instruction:{','.join(parsed.unsafe_reasons)}"]
        intent.ambiguities = [
            AmbiguityModel(
                kind="unsafe_or_unsupported",
                description="instruction requests unsupported or unsafe behavior",
                reference="",
            )
        ]
        return intent
    if parsed.parse_failed:
        intent.expected_status = "INFEASIBLE"
        intent.reasons = ["unsupported_instruction:" + "; ".join(parsed.parse_reasons)]
        intent.ambiguities = [
            AmbiguityModel(
                kind="unsafe_or_unsupported",
                description="instruction is not expressible in the supported planning language",
                reference="",
            )
        ]
        return intent

    # Resolve every distinct reference deterministically.
    resolved: list[ReferenceResolution] = []
    seen_ids: set[str] = set()
    for expr in parsed.references:
        if expr.ref_id in seen_ids:
            continue
        seen_ids.add(expr.ref_id)
        resolution = resolve_reference(
            expr,
            graph,
            config,
            allow_empty_obstruction=(
                expr is parsed.obstruction_ref and parsed.action_kind == "obstruction"
            ),
        )
        resolved.append(resolution)
    intent.resolutions = resolved
    res_map = intent.resolution_map()

    ambiguous = [res for res in resolved if res.status == "AMBIGUOUS"]
    uncertain = [res for res in resolved if res.status in ("UNCERTAIN", "UNSUPPORTED")]
    missing = [res for res in resolved if res.status == "NOT_FOUND"]
    queries = _dedupe_queries(
        [res.perception_query for res in resolved if res.status != "RESOLVED"], config
    )
    if ambiguous:
        intent.expected_status = "NEEDS_CLARIFICATION"
        intent.ambiguities = [_ambiguity_from_resolution(res) for res in ambiguous]
        intent.perception_queries = queries
        intent.reasons = [res.message for res in ambiguous]
        return intent
    if uncertain or missing:
        intent.expected_status = "PERCEPTION_NEEDED"
        intent.ambiguities = [_ambiguity_from_resolution(res) for res in (uncertain + missing)]
        intent.perception_queries = queries or ["inventory"]
        intent.reasons = [res.message for res in (uncertain + missing)]
        return intent

    # Primary target(s).
    target_ids: list[str] = []
    if parsed.target_ref is not None:
        target_res = res_map.get(parsed.target_ref.ref_id)
        if target_res is None or not target_res.resolved:
            target_res = resolve_reference(
                parsed.target_ref,
                graph,
                config,
                allow_empty_obstruction=parsed.action_kind == "obstruction",
            )
            intent.resolutions.append(target_res)
        target_ids = list(target_res.object_ids)
    obstruction_target_id = ""
    if parsed.obstruction_target_ref is not None:
        obs_target_res = res_map.get(parsed.obstruction_target_ref.ref_id)
        if obs_target_res is not None and obs_target_res.resolved:
            obstruction_target_id = obs_target_res.resolved_object_id
        intent.obstruction_target_id = obstruction_target_id
    if parsed.action_kind == "obstruction":
        obstruction_res = (
            res_map.get(parsed.obstruction_ref.ref_id) if parsed.obstruction_ref else None
        )
        target_ids = list(obstruction_res.object_ids) if obstruction_res else target_ids
        intent.obstruction_ids = list(target_ids)
        if not obstruction_target_id:
            intent.expected_status = "PERCEPTION_NEEDED"
            intent.reasons = ["obstruction target could not be resolved"]
            intent.ambiguities = [
                AmbiguityModel(
                    kind="missing_object",
                    description="obstruction target could not be uniquely resolved",
                )
            ]
            return intent

    # Destination resolution.
    destination: dict[str, Any] | None = None
    destination_kind = parsed.destination_kind
    if parsed.destination_ref is not None:
        dest_res = res_map.get(parsed.destination_ref.ref_id)
        if dest_res is None or not dest_res.resolved:
            dest_res = resolve_reference(parsed.destination_ref, graph, config)
        dest_ids = list(dest_res.object_ids)
        if len(dest_ids) != 1:
            intent.expected_status = (
                "AMBIGUOUS" if dest_res.status == "AMBIGUOUS" else "NEEDS_CLARIFICATION"
            )
            intent.expected_status = "NEEDS_CLARIFICATION"
            intent.ambiguities = [_ambiguity_from_resolution(dest_res)]
            intent.perception_queries = _dedupe_queries([dest_res.perception_query], config)
            intent.reasons = [dest_res.message]
            return intent
        dest_id = dest_ids[0]
        dest_node = graph.object_by_id(dest_id)
        if dest_node is None:
            intent.expected_status = "PERCEPTION_NEEDED"
            intent.reasons = [f"MISSING_OBJECT: destination {dest_id} is not in the scene"]
            intent.perception_queries = _dedupe_queries(
                [parsed.destination_ref.phrase] if parsed.destination_ref else [], config
            ) or ["inventory"]
            intent.ambiguities = [
                AmbiguityModel(
                    kind="missing_object",
                    description=intent.reasons[0],
                    reference=parsed.destination_ref.phrase if parsed.destination_ref else "",
                )
            ]
            return intent
        if str(dest_node.node_kind) == "visual_region":
            destination_kind = "marked_region"
        elif destination_kind == "marked_region" and str(dest_node.node_kind) != "visual_region":
            intent.expected_status = "INFEASIBLE"
            intent.reasons = [
                f"UNSAFE_OR_UNSUPPORTED_INSTRUCTION: destination {dest_id} is not an observed "
                "marked region"
            ]
            intent.ambiguities = [
                AmbiguityModel(
                    kind="infeasible_geometry",
                    description=intent.reasons[0],
                    reference=parsed.destination_ref.phrase,
                )
            ]
            return intent
        if destination_kind not in (
            "container",
            "support_object",
            "relative_object",
            "marked_region",
        ):
            intent.expected_status = "INFEASIBLE"
            intent.reasons = [
                f"UNSAFE_OR_UNSUPPORTED_INSTRUCTION: unsupported destination kind "
                f"{destination_kind!r}"
            ]
            intent.ambiguities = [
                AmbiguityModel(
                    kind="unsafe_or_unsupported",
                    description=intent.reasons[0],
                    reference=parsed.destination_ref.phrase,
                )
            ]
            return intent
        if destination_kind == "relative_object" and not parsed.relation:
            intent.expected_status = "INFEASIBLE"
            intent.reasons = [
                "UNSAFE_OR_UNSUPPORTED_INSTRUCTION: relative placement relation is missing"
            ]
            return intent
        destination = {
            "kind": destination_kind,
            "object_id": dest_id,
            "relation": parsed.relation,
            "phrase": parsed.destination_ref.phrase,
            "interior_valid": bool(dest_node.interior is not None and dest_node.interior.valid),
        }
    intent.destination = destination

    # Protected objects and prohibited destinations.
    protected_ids: list[str] = []
    for ref in parsed.protected_refs:
        res = res_map.get(ref.ref_id)
        if res is not None and res.resolved:
            protected_ids.extend(res.object_ids)
    protected_ids = sorted(set(protected_ids))
    intent.protected_ids = protected_ids
    prohibited_ids: list[str] = []
    for ref in parsed.prohibited_refs:
        res = res_map.get(ref.ref_id)
        if res is not None and res.resolved:
            prohibited_ids.extend(res.object_ids)
    prohibited_ids = sorted(set(prohibited_ids))

    # Underspecified destination / clear-table / separate checks.
    if parsed.intent_family in ("clear_table", "separate_group", "obstruction_remove_and_pick"):
        if parsed.intent_family == "obstruction_remove_and_pick" and target_ids:
            pass  # obstruction removal requires a destination below
        if parsed.destination_ref is None:
            intent.expected_status = "NEEDS_CLARIFICATION"
            description = (
                "instruction requires a placement destination for the objects to move"
                if parsed.intent_family == "obstruction_remove_and_pick"
                else "instruction does not specify a destination for the moved objects"
            )
            intent.ambiguities = [
                AmbiguityModel(
                    kind="underspecified_destination",
                    description=description,
                    reference="",
                    question="Where should the selected objects be placed?",
                )
            ]
            intent.reasons = [description]
            intent.perception_queries = []
            # Still record target/protected context for clarification.
            intent.target_ids = target_ids
            intent.obstruction_ids = list(target_ids)
            return intent

    # Clear table target set excludes protected objects and the destination itself.
    if parsed.intent_family == "clear_table":
        all_generic = ReferenceExpression(
            ref_id="implicit_all_objects",
            role="target",
            phrase="all objects",
            category="object",
            quantifier="all",
        )
        implicit = resolve_reference(all_generic, graph, config)
        intent.resolutions.append(implicit)
        if implicit.status == "AMBIGUOUS" or implicit.status == "UNCERTAIN":
            intent.expected_status = (
                "NEEDS_CLARIFICATION" if implicit.status == "AMBIGUOUS" else "PERCEPTION_NEEDED"
            )
            intent.ambiguities = [_ambiguity_from_resolution(implicit)]
            intent.perception_queries = _dedupe_queries([implicit.perception_query], config)
            intent.reasons = [implicit.message]
            return intent
        target_ids = list(implicit.object_ids)
        if destination is not None:
            target_ids = [oid for oid in target_ids if oid != destination["object_id"]]
        target_ids = [oid for oid in target_ids if oid not in set(protected_ids)]
    if parsed.intent_family == "separate_group":
        # Separation retains other objects unless they are the protected set;
        # target group is already quantifier=all.
        pass
    if parsed.action_kind == "obstruction":
        target_ids = [oid for oid in target_ids if oid not in set(protected_ids)]

    # Remove protected objects excluded by "except" only when the instruction's
    # protected role came from an explicit exception. "without moving X" also
    # requires X not to be in the moved target set (contradiction if it is).
    except_refs = {ref.ref_id for ref in parsed.protected_refs if "except" in parsed.normalized}
    contradiction_reasons: list[str] = []
    if parsed.protected_refs:
        target_set = set(target_ids)
        protected_set = set(protected_ids)
        overlap = sorted(target_set & protected_set)
        if overlap:
            # "except" protects by exclusion; any other overlap is contradictory.
            if except_refs:
                target_ids = [oid for oid in target_ids if oid not in protected_set]
                overlap = []
            else:
                contradiction_reasons.append(
                    "CONTRADICTORY_CONSTRAINTS: instruction requires moving protected object(s) "
                    f"{', '.join(overlap)} while forbidding their movement"
                )

    if parsed.target_ref is not None and parsed.target_ref.quantifier == "all":
        intent.target_quantifier_all = True

    # Size ordering constraints and goals.
    if parsed.action_kind in ("stack_order", "arrange_order"):
        order = parsed.order or "descending"
        if len(target_ids) < 2:
            intent.expected_status = "INFEASIBLE"
            intent.reasons = [
                "INSUFFICIENT_TARGETS: size-ordered arrangement requires at least two "
                "resolved objects"
            ]
            intent.ambiguities = [
                AmbiguityModel(
                    kind="infeasible_geometry",
                    description=intent.reasons[0],
                    reference=parsed.target_ref.phrase if parsed.target_ref else "",
                    candidate_object_ids=target_ids,
                )
            ]
            return intent
        ordered_ids, issue = _size_sorted_ids(target_ids, graph, order, config)
        if issue is not None:
            intent.expected_status = "NEEDS_CLARIFICATION"
            intent.reasons = [issue]
            intent.ambiguities = [
                AmbiguityModel(
                    kind="uncertain_observation",
                    description=issue,
                    reference=parsed.target_ref.phrase if parsed.target_ref else "",
                    candidate_object_ids=target_ids,
                    question="Object sizes cannot be ordered deterministically; clarify or refresh.",
                )
            ]
            return intent
        intent.ordered_ids = ordered_ids
        target_ids = list(ordered_ids)
        intent.constraints.append(
            make_constraint(
                "order_by_size" if parsed.action_kind == "arrange_order" else "stack_order",
                object_ids=list(ordered_ids),
                order=order,
                arrangement=parsed.arrangement,
            )
        )
        intent.goals.append(
            GoalPredicateModel(
                predicate="ordered_by_size",
                subject_ids=list(ordered_ids),
                order=order,
                arrangement=parsed.arrangement,
            )
        )

    # Stacking on another object.
    if parsed.action_kind == "stack_on" and destination is not None:
        if destination["object_id"] in target_ids:
            contradiction_reasons.append(
                "CONTRADICTORY_CONSTRAINTS: support object cannot be the object being stacked"
            )
        if len(target_ids) != 1:
            contradiction_reasons.append(
                "CONTRADICTORY_CONSTRAINTS: stack-on instruction requires one target object"
            )

    # Relative placement reference cannot be the target itself.
    if (
        destination is not None
        and destination["kind"] == "relative_object"
        and destination["object_id"] in target_ids
    ):
        contradiction_reasons.append(
            "CONTRADICTORY_CONSTRAINTS: relative-placement reference object cannot be the target"
        )

    # Prohibited destination contradiction.
    if destination is not None and destination["object_id"] in prohibited_ids:
        contradiction_reasons.append(
            f"PROHIBITED_DESTINATION: destination {destination['object_id']} is explicitly "
            "prohibited by the instruction"
        )

    if contradiction_reasons:
        intent.expected_status = "INFEASIBLE"
        intent.reasons = sorted(set(contradiction_reasons))
        intent.ambiguities = [
            AmbiguityModel(
                kind="contradictory_constraints",
                description=intent.reasons[0],
            )
        ]
        return intent

    if parsed.action_kind not in (
        "stack_order",
        "arrange_order",
        "move_home",
        "move_to_perception_pose",
        "retreat",
        "release",
    ):
        if not target_ids and parsed.action_kind != "obstruction":
            intent.expected_status = (
                "PERCEPTION_NEEDED" if not parsed.protected_refs else "INFEASIBLE"
            )
            intent.reasons = [
                "MISSING_OBJECT: instruction did not resolve any actionable target object"
            ]
            intent.perception_queries = ["inventory"]
            intent.ambiguities = [
                AmbiguityModel(
                    kind="missing_object",
                    description=intent.reasons[0],
                )
            ]
            return intent
        if len(target_ids) > 1 and parsed.action_kind not in (
            "pick_place",
            "multi_move",
            "push",
            "obstruction",
        ):
            intent.expected_status = "INFEASIBLE"
            intent.reasons = [
                "UNSAFE_OR_UNSUPPORTED_INSTRUCTION: multiple target objects require a "
                "placement destination"
            ]
            intent.ambiguities = [
                AmbiguityModel(
                    kind="unsafe_or_unsupported",
                    description=intent.reasons[0],
                )
            ]
            return intent

    # Persist constraints.
    if protected_ids:
        intent.constraints.append(make_constraint("do_not_move", object_ids=protected_ids))
    if (
        parsed.target_quantifier_all
        and target_ids
        and parsed.action_kind
        in (
            "pick_place",
            "multi_move",
            "push",
            "obstruction",
        )
    ):
        intent.constraints.append(
            make_constraint(
                "move_all_matching",
                object_ids=list(target_ids),
                category=(
                    parsed.target_ref.category
                    if parsed.target_ref and parsed.target_ref.category not in ("object", None)
                    else None
                ),
                color=parsed.target_ref.color if parsed.target_ref else None,
            )
        )
    for spec in parsed.preserve_relations:
        subj_res = res_map.get(spec.subject.ref_id)
        obj_res = res_map.get(spec.object.ref_id)
        if (
            subj_res is not None
            and obj_res is not None
            and subj_res.resolved
            and obj_res.resolved
            and len(subj_res.object_ids) == 1
            and len(obj_res.object_ids) == 1
        ):
            subject_id = subj_res.object_ids[0]
            object_id = obj_res.object_ids[0]
            intent.constraints.append(
                make_constraint(
                    "preserve_relation",
                    subject_id=subject_id,
                    relation=spec.relation,
                    object_id=object_id,
                )
            )
            intent.goals.append(
                GoalPredicateModel(
                    predicate="relative",
                    subject_ids=[subject_id],
                    object_id=object_id,
                    relation=spec.relation,  # type: ignore[arg-type]
                )
            )
    if destination is not None and destination["kind"] == "container" and target_ids:
        intent.constraints.append(
            make_constraint(
                "place_in_container",
                object_ids=list(target_ids),
                object_id=destination["object_id"],
            )
        )
    if prohibited_ids:
        intent.constraints.append(
            make_constraint("prohibit_destination", object_ids=prohibited_ids)
        )

    # Goal predicates by action kind.
    if parsed.action_kind in ("stack_order", "arrange_order"):
        pass  # already added ordered_by_size goal
    elif parsed.action_kind == "obstruction":
        if destination is not None and target_ids:
            intent.goals.extend(_destination_goals(intent, target_ids, destination))
        if parsed.pick_after_obstruction and obstruction_target_id:
            intent.goals.append(
                GoalPredicateModel(predicate="holding", subject_ids=[obstruction_target_id])
            )
    elif parsed.action_kind == "move_home":
        intent.goals = []
    elif parsed.action_kind == "move_to_perception_pose":
        intent.goals = []
    elif parsed.action_kind == "retreat":
        intent.goals = []
    elif parsed.action_kind == "release":
        intent.goals = [GoalPredicateModel(predicate="gripper_empty")]
    elif parsed.action_kind in ("pick_only", "grasp_only"):
        if len(target_ids) == 1:
            intent.goals = [GoalPredicateModel(predicate="holding", subject_ids=target_ids)]
    elif parsed.action_kind == "stack_on" and destination is not None and len(target_ids) == 1:
        intent.goals = [
            GoalPredicateModel(
                predicate="on_top_of",
                subject_ids=list(target_ids),
                object_id=destination["object_id"],
            )
        ]
    elif parsed.action_kind == "push":
        if destination is None or destination["kind"] != "marked_region":
            intent.expected_status = "INFEASIBLE"
            intent.reasons = [
                "UNSAFE_OR_UNSUPPORTED_INSTRUCTION: push is only supported toward an observed "
                "marked region"
            ]
            intent.ambiguities = [
                AmbiguityModel(
                    kind="unsupported_instruction",
                    description=intent.reasons[0],
                    reference=parsed.destination_ref.phrase if parsed.destination_ref else "",
                )
            ]
            return intent
        intent.goals = [
            GoalPredicateModel(
                predicate="in_region",
                subject_ids=list(target_ids),
                object_id=destination["object_id"],
            )
        ]
    elif destination is not None:
        if len(target_ids) > 1 and parsed.action_kind == "pick_place":
            parsed.action_kind = "multi_move"
            parsed.intent_family = "multi_object_move"
            intent.intent_family = "multi_object_move"
        intent.goals.extend(_destination_goals(intent, target_ids, destination))
        if parsed.action_kind == "multi_move":
            parsed.intent_family = "multi_object_move"
            intent.intent_family = "multi_object_move"
    else:
        intent.expected_status = "NEEDS_CLARIFICATION"
        intent.reasons = ["UNDERSPECIFIED_DESTINATION: instruction is missing an actionable goal"]
        intent.ambiguities = [
            AmbiguityModel(
                kind="underspecified_destination",
                description=intent.reasons[0],
            )
        ]
        return intent

    intent.target_ids = (
        sorted(set(target_ids))
        if parsed.action_kind != "stack_order" and parsed.action_kind != "arrange_order"
        else target_ids
    )
    intent.feasibility_pending = intent.expected_status == "PLAN"
    return intent


def _destination_goals(
    intent: GroundedIntent,
    target_ids: list[str],
    destination: dict[str, Any],
) -> list[GoalPredicateModel]:
    kind = destination["kind"]
    object_id = destination["object_id"]
    if kind == "container":
        return [
            GoalPredicateModel(
                predicate="inside", subject_ids=list(target_ids), object_id=object_id
            )
        ]
    if kind == "marked_region":
        return [
            GoalPredicateModel(
                predicate="in_region", subject_ids=list(target_ids), object_id=object_id
            )
        ]
    if kind == "support_object":
        return [
            GoalPredicateModel(
                predicate="on_top_of", subject_ids=list(target_ids), object_id=object_id
            )
        ]
    if kind == "relative_object":
        return [
            GoalPredicateModel(
                predicate="relative",
                subject_ids=list(target_ids),
                object_id=object_id,
                relation=destination.get("relation"),
            )
        ]
    return []


__all__ = [
    "GroundedIntent",
    "ParsedInstruction",
    "PreserveRelationSpec",
    "PhraseParseError",
    "analyze_instruction",
    "detect_unsafe_instruction",
    "ground_instruction",
    "scan_untrusted_plan_text",
]
