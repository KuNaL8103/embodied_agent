"""ROS-independent local LLM symbolic planning service with bounded repair."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from embodied_scene.configuration import load_scene_config
from embodied_scene.graph import SceneGraphModel
from embodied_skills.configuration import load_skills_config

from .catalog import SkillCatalog, load_skill_catalog
from .configuration import PlanningConfig, load_planning_config
from .instruction import (
    GroundedIntent,
    ParsedInstruction,
    analyze_instruction,
    ground_instruction,
    parse_reference_phrase,
)
from .llm_client import LlmError, LlmResponse, ModelIdentity, OllamaClient
from .prompts import (
    build_extraction_system_prompt,
    build_extraction_user_message,
    build_plan_user_message,
    build_scene_llm_view,
    build_system_prompt,
    sanitize_untrusted_text,
)
from .resolver import (
    ReferenceExpression,
    category_query_phrase,
    normalize_color,
    normalize_text,
)
from .schemas import (
    AmbiguityModel,
    ExtractionResultModel,
    GenerationStatsModel,
    LlmExtractionModel,
    LlmPlanModel,
    ModelIdentityModel,
    PlanResultModel,
    PlanStatus,
    PlanValidationErrorModel,
    ValidationReportModel,
    extraction_json_schema,
    make_constraint,
    plan_json_schema,
)
from .symbolic_state import SymbolicState, parse_holding_state
from .validator import (
    PlanValidationResult,
    ValidationContext,
    assess_feasibility,
    scene_graph_errors,
    validate_plan,
)

ProgressCallback = Callable[[str, float, str], None]

_OPERATIONAL_ERROR_CODES = frozenset(
    {
        "OLLAMA_UNAVAILABLE",
        "MODEL_UNAVAILABLE",
        "MODEL_DIGEST_MISMATCH",
        "REQUEST_TIMEOUT",
        "CANCELLED",
        "NETWORK_ERROR",
        "HTTP_ERROR",
        "SERVER_ERROR",
        "UNEXPECTED_API_RESPONSE",
        "INVALID_ENDPOINT",
        "REMOTE_ENDPOINT_REJECTED",
        "INVALID_REQUEST",
        "INVALID_SCENE_GRAPH",
        "SCENE_REQUIRED",
        "STALE_SCENE",
        "SCENE_NOT_USABLE",
        "SCENE_NOT_LIVE",
        "SCENE_TOO_LARGE",
        "HOLDING_STATE_INVALID",
        "INVALID_MODE",
    }
)


@dataclass
class PlanningRequest:
    mode: str = "PLAN"
    instruction: str = ""
    scene_graph: SceneGraphModel | None = None
    scene_graph_json: str = ""
    holding_state_json: str = ""
    previous_plan_json: str = ""
    failure_context: str = ""
    request_id: str = ""
    expected_scene_version: int = 0
    expected_reset_generation: int = 0
    require_reset_generation: bool = False
    allow_clarification_request: bool = True
    timeout_s: float = 0.0
    allow_recorded_scene: bool = True


@dataclass
class _AttemptRecord:
    attempt_index: int
    kind: str
    schema_valid: bool = False
    semantic_valid: bool = False
    error_code: str = ""
    error_message: str = ""
    raw_content: str = ""
    parsed_plan: dict[str, Any] | None = None
    errors: list[PlanValidationErrorModel] = field(default_factory=list)
    latency_s: float = 0.0
    load_latency_s: float = 0.0
    prompt_tokens: int = 0
    output_tokens: int = 0
    truncated: bool = False
    call_wall_s: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "attempt_index": int(self.attempt_index),
            "kind": self.kind,
            "schema_valid": bool(self.schema_valid),
            "semantic_valid": bool(self.semantic_valid),
            "error_code": self.error_code,
            "error_message": self.error_message,
            "raw_content": self.raw_content,
            "parsed_plan": self.parsed_plan,
            "errors": [error.model_dump(mode="json") for error in self.errors],
            "latency_s": round(float(self.latency_s), 6),
            "load_latency_s": round(float(self.load_latency_s), 6),
            "prompt_tokens": int(self.prompt_tokens),
            "output_tokens": int(self.output_tokens),
            "truncated": bool(self.truncated),
            "call_wall_s": round(float(self.call_wall_s), 6),
        }


def _utc_stamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def new_trace_id() -> str:
    return f"plan-{_utc_stamp()}-{uuid.uuid4().hex[:10]}"


def _identity_model(identity: ModelIdentity | None, fallback_name: str = "") -> ModelIdentityModel:
    if identity is None:
        return ModelIdentityModel(name=fallback_name)
    return ModelIdentityModel(**identity.as_dict())


class PlanningService:
    """Local deterministic planning core; no ROS imports and no motion calls."""

    def __init__(
        self,
        *,
        config_dir: Path | str | None = None,
        config: PlanningConfig | None = None,
        llm_client: OllamaClient | None = None,
        trace_enabled: bool | None = None,
        write_traces: bool | None = None,
    ) -> None:
        self.config = config or load_planning_config(config_dir)
        self.catalog: SkillCatalog = load_skill_catalog(self.config)
        base_dir = Path(self.config.config_path).resolve().parent
        scene_path = base_dir / self.config.files.scene_config_file
        skills_path = base_dir / self.config.files.skills_config_file
        safety_path = base_dir / self.config.files.safety_config_file
        self.scene_config = load_scene_config(
            base_dir, config_file=scene_path if scene_path.is_file() else None
        )
        self.skills_config = load_skills_config(
            base_dir, config_file=skills_path if skills_path.is_file() else None
        )
        workspace_bounds = self._load_workspace_bounds(safety_path)
        self.context = ValidationContext(
            config=self.config,
            catalog=self.catalog,
            scene_config=self.scene_config,
            skills_config=self.skills_config,
            workspace_bounds=workspace_bounds,
        )
        self.llm = llm_client or OllamaClient(self.config.llm)
        self.trace_enabled = (
            bool(self.config.planning.trace_enabled)
            if trace_enabled is None
            else bool(trace_enabled)
        )
        self.write_traces = self.trace_enabled if write_traces is None else bool(write_traces)
        root = base_dir.parent
        self.trace_dir = Path(self.config.planning.trace_dir)
        if not self.trace_dir.is_absolute():
            self.trace_dir = root / self.trace_dir
        self._plan_schema = plan_json_schema()
        self._extraction_schema = extraction_json_schema()

    @staticmethod
    def _allowed_skills_for_grounded(grounded: GroundedIntent) -> set[str]:
        action = grounded.parsed.action_kind
        mapping = {
            "pick_place": {"pick", "place"},
            "multi_move": {"pick", "place"},
            "place_region": {"pick", "place"},
            "place_on_support": {"pick", "place"},
            "place_relative": {"pick", "place"},
            "stack_on": {"pick", "stack"},
            "stack_order": {"pick", "stack"},
            "arrange_order": {"pick", "place"},
            "push": {"push"},
            "pick_only": {"pick"},
            "grasp_only": {"grasp"},
            "release": {"release"},
            "move_home": {"move_home"},
            "move_to_perception_pose": {"move_to_perception_pose"},
            "retreat": {"retreat"},
            "obstruction": {"pick", "place"},
        }
        return set(mapping.get(action, {"pick", "place"}))

    @staticmethod
    def _load_workspace_bounds(safety_path: Path) -> dict[str, Any]:
        default = {
            "workspace_bounds_m": {
                "x": [0.0, 1.0],
                "y": [-0.9, 0.9],
                "z": [0.0, 1.4],
            }
        }
        if not safety_path.is_file():
            return default
        try:
            data = yaml.safe_load(safety_path.read_text(encoding="utf-8"))
            block = data.get("safety_monitor", {})
            bounds = block.get("workspace_bounds_m") if isinstance(block, dict) else None
            if isinstance(bounds, dict):
                return {"workspace_bounds_m": bounds}
        except Exception:  # noqa: BLE001
            return default
        return default

    # --------------------------------------------------------------- utilities
    @staticmethod
    def _progress(
        callback: ProgressCallback | None, phase: str, value: float, message: str = ""
    ) -> None:
        if callback is None:
            return
        try:
            callback(str(phase), max(0.0, min(1.0, float(value))), str(message))
        except Exception:  # noqa: BLE001
            pass

    def _write_trace(self, result: PlanResultModel | ExtractionResultModel) -> None:
        if not self.write_traces:
            return
        try:
            self.trace_dir.mkdir(parents=True, exist_ok=True)
            path = self.trace_dir / f"{result.trace_id}.json"
            temporary = path.with_suffix(".json.tmp")
            temporary.write_text(
                json.dumps(result.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            temporary.replace(path)
        except Exception:  # noqa: BLE001
            pass

    @staticmethod
    def _plan_error(
        code: str,
        message: str,
        *,
        step_index: int | None = None,
        object_id: str = "",
        repairable: bool = True,
    ) -> PlanValidationErrorModel:
        return PlanValidationErrorModel(
            code=code,
            message=str(message)[:400],
            step_index=step_index,
            object_id=str(object_id or ""),
            repairable=repairable,
        )

    def _parse_scene(self, request: PlanningRequest) -> tuple[SceneGraphModel | None, str]:
        if request.scene_graph is not None:
            return request.scene_graph, ""
        text = str(request.scene_graph_json or "").strip()
        if not text:
            return None, "scene_graph_json is required"
        try:
            return SceneGraphModel.from_json(text), ""
        except (ValidationError, ValueError, TypeError) as exc:
            return None, f"invalid scene graph JSON: {exc}"

    def _base_result(
        self,
        *,
        request: PlanningRequest,
        graph: SceneGraphModel,
        state: SymbolicState | None,
        mode: str,
        trace_id: str,
        prompt_version: str | None = None,
        model_identity: ModelIdentity | None = None,
    ) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "request_id": str(request.request_id or ""),
            "trace_id": trace_id,
            "mode": mode,
            "status": PlanStatus.PLANNING_FAILED.value,
            "objective": sanitize_untrusted_text(request.instruction, max_chars=200),
            "scene_id": str(graph.scene_id),
            "scene_version": int(graph.metadata.scene_version),
            "reset_generation": int(graph.metadata.reset_generation),
            "scene_source_mode": str(graph.metadata.source_mode or ""),
            "holding_state_source": state.holding.source if state is not None else "unknown",
            "model_identity": _identity_model(model_identity, self.config.llm.model).model_dump(
                mode="json"
            ),
            "prompt_version": prompt_version or self.config.prompt.version,
            "catalog_hash": self.catalog.content_hash,
            "config_hash": self.config.config_hash,
        }

    def _failure_result(
        self,
        *,
        request: PlanningRequest,
        graph: SceneGraphModel | None,
        state: SymbolicState | None,
        mode: str,
        trace_id: str,
        error_code: str,
        error_message: str,
        errors: list[PlanValidationErrorModel] | None = None,
        generation: GenerationStatsModel | None = None,
        model_identity: ModelIdentity | None = None,
        prompt_version: str | None = None,
        expected_status: str = "",
    ) -> PlanResultModel:
        draft: dict[str, Any] = {
            "schema_version": 1,
            "request_id": str(request.request_id or ""),
            "trace_id": trace_id,
            "mode": mode,
            "status": PlanStatus.PLANNING_FAILED.value,
            "objective": sanitize_untrusted_text(request.instruction, max_chars=200),
            "scene_id": str(graph.scene_id) if graph is not None else "",
            "scene_version": (int(graph.metadata.scene_version) if graph is not None else 0),
            "reset_generation": (int(graph.metadata.reset_generation) if graph is not None else 0),
            "scene_source_mode": (
                str(graph.metadata.source_mode or "") if graph is not None else ""
            ),
            "holding_state_source": state.holding.source if state is not None else "unknown",
            "model_identity": _identity_model(model_identity, self.config.llm.model).model_dump(
                mode="json"
            ),
            "prompt_version": prompt_version or self.config.prompt.version,
            "catalog_hash": self.catalog.content_hash,
            "config_hash": self.config.config_hash,
            "error_code": error_code,
            "error_message": str(error_message),
            "validation_report": ValidationReportModel(
                valid=False,
                expected_status=expected_status,
                errors=list(errors or []),
                checks=["failure_boundary"],
                catalog_hash=self.catalog.content_hash,
                prompt_version=self.config.prompt.version,
            ).model_dump(mode="json"),
            "generation": (generation or GenerationStatsModel()).model_dump(mode="json"),
        }
        result = PlanResultModel.model_validate(draft)
        self._write_trace(result)
        return result

    def failure_result(
        self,
        *,
        request: PlanningRequest,
        error_code: str,
        error_message: str,
        graph: SceneGraphModel | None = None,
        state: SymbolicState | None = None,
        mode: str | None = None,
        trace_id: str | None = None,
        errors: list[PlanValidationErrorModel] | None = None,
        generation: GenerationStatsModel | None = None,
        model_identity: ModelIdentity | None = None,
    ) -> PlanResultModel:
        """Public structured failure builder for node/busy/cancel/timeout paths."""

        return self._failure_result(
            request=request,
            graph=graph,
            state=state,
            mode=mode or str(request.mode or "PLAN").upper(),
            trace_id=trace_id or new_trace_id(),
            error_code=error_code,
            error_message=error_message,
            errors=errors,
            generation=generation,
            model_identity=model_identity,
        )

    # ------------------------------------------------------------- main entries
    def plan(
        self,
        request: PlanningRequest,
        *,
        cancel: Any = None,
        progress: ProgressCallback | None = None,
    ) -> PlanResultModel:
        mode = str(request.mode or "PLAN").strip().upper()
        if mode == "EXTRACT_QUERIES":
            extraction = self.extract_queries(request, cancel=cancel, progress=progress)
            if isinstance(extraction, ExtractionResultModel):
                # Mirror into a PlanResultModel only for uniform node handling;
                # node uses extraction_result for EXTRACT_QUERIES mode instead.
                return self._extraction_to_plan_result(extraction)
            return extraction
        if mode not in ("PLAN", "REPAIR"):
            return self._failure_result(
                request=request,
                graph=None,
                state=None,
                mode=mode,
                trace_id=new_trace_id(),
                error_code="INVALID_MODE",
                error_message=f"mode must be EXTRACT_QUERIES, PLAN or REPAIR; got {request.mode!r}",
            )
        return self._plan_or_repair(request, mode=mode, cancel=cancel, progress=progress)

    def extract_queries(
        self,
        request: PlanningRequest,
        *,
        cancel: Any = None,
        progress: ProgressCallback | None = None,
    ) -> ExtractionResultModel:
        trace_id = new_trace_id()
        started = time.monotonic()
        instruction = str(request.instruction or "").strip()
        if not instruction:
            return self._extraction_failure(
                request=request,
                trace_id=trace_id,
                error_code="INVALID_REQUEST",
                error_message="instruction must be non-empty",
            )
        parsed = analyze_instruction(instruction, config=self.config)
        graph, _graph_error = self._parse_scene(request)
        grounded: GroundedIntent | None = None
        if graph is not None:
            scene_errors = scene_graph_errors(
                graph, self.config, allow_recorded_scene=request.allow_recorded_scene
            )
            if scene_errors:
                return self._extraction_failure(
                    request=request,
                    trace_id=trace_id,
                    error_code=scene_errors[0].code,
                    error_message=scene_errors[0].message,
                    errors=scene_errors,
                )
            try:
                holding, held_snapshot = parse_holding_state(request.holding_state_json)
            except ValueError as exc:
                return self._extraction_failure(
                    request=request,
                    trace_id=trace_id,
                    error_code="HOLDING_STATE_INVALID",
                    error_message=str(exc),
                )
            SymbolicState.from_graph(graph, holding, held_snapshot, self.config)
            grounded = ground_instruction(parsed, graph, self.config)
        self._progress(progress, "EXTRACTING_QUERIES", 0.1, "analyzing instruction")

        generation = GenerationStatsModel(llm_called=False)
        if parsed.unsafe_reasons or parsed.parse_failed:
            reasons = (
                [f"UNSAFE_OR_UNSUPPORTED_INSTRUCTION: {','.join(parsed.unsafe_reasons)}"]
                if parsed.unsafe_reasons
                else ["UNSUPPORTED_INSTRUCTION: " + "; ".join(parsed.parse_reasons)]
            )
            return self._extraction_result_from_deterministic(
                request=request,
                graph=graph,
                parsed=parsed,
                grounded=grounded,
                trace_id=trace_id,
                status="INFEASIBLE",
                reasons=reasons,
                generation=generation,
                validation_errors=[
                    self._plan_error(
                        "UNSAFE_OR_UNSUPPORTED_INSTRUCTION", reasons[0], repairable=False
                    )
                ],
            )
        identity: ModelIdentity | None = None
        try:
            identity = self.llm.model_identity()
        except LlmError as exc:
            return self._extraction_failure(
                request=request,
                trace_id=trace_id,
                error_code=exc.code,
                error_message=exc.message,
            )
        self._progress(progress, "GENERATING_PLAN", 0.25, "extracting referring expressions")
        messages = self._extraction_messages(parsed.normalized, validate_feedback=None)
        attempts: list[_AttemptRecord] = []
        current_feedback: dict[str, Any] | None = None
        final_extraction: LlmExtractionModel | None = None
        repair_count = 0
        max_repairs = int(self.config.planning.max_repair_attempts)
        for loop_index in range(max_repairs + 1):
            is_repair = loop_index > 0
            if is_repair:
                self._progress(
                    progress,
                    "REPAIRING_PLAN",
                    min(0.9, 0.45 + 0.15 * loop_index),
                    "repairing referring-expression extraction",
                )
                messages = self._extraction_messages(
                    parsed.normalized, validate_feedback=current_feedback
                )
                repair_count += 1
            call_started = time.monotonic()
            attempt = _AttemptRecord(
                attempt_index=loop_index,
                kind="extraction_repair" if is_repair else "extraction",
            )
            try:
                response = self.llm.chat_structured(
                    messages,
                    self._extraction_schema,
                    timeout_s=self._effective_timeout(request),
                    cancel=cancel,
                )
            except LlmError as exc:
                attempt.call_wall_s = time.monotonic() - call_started
                attempt.error_code = exc.code
                attempt.error_message = exc.message
                if exc.code == "TRUNCATED_OUTPUT":
                    attempt.truncated = True
                    raw = str((exc.details or {}).get("content") or "")
                    attempt.raw_content = raw
                    attempt.errors = [
                        self._plan_error(
                            "TRUNCATED_OUTPUT",
                            "model output was truncated at the token limit",
                            repairable=True,
                        )
                    ]
                    attempts.append(attempt)
                    current_feedback = {
                        "previous_plan_json": raw,
                        "errors": [error.model_dump(mode="json") for error in attempt.errors],
                    }
                    continue
                attempts.append(attempt)
                if exc.code in _OPERATIONAL_ERROR_CODES or exc.code not in (
                    "TRUNCATED_OUTPUT",
                    "INVALID_RESPONSE",
                ):
                    generation = self._generation_stats(
                        attempts,
                        identity,
                        semantic_valid_final=False,
                        repair_count=repair_count,
                        end_to_end_s=time.monotonic() - started,
                    )
                    return self._extraction_failure(
                        request=request,
                        trace_id=trace_id,
                        error_code=exc.code,
                        error_message=exc.message,
                        generation=generation,
                        model_identity=identity,
                        errors=attempt.errors,
                    )
                current_feedback = {
                    "previous_plan_json": attempt.raw_content,
                    "errors": [
                        self._plan_error(
                            "INVALID_RESPONSE", "model response was not valid structured JSON"
                        ).model_dump(mode="json")
                    ],
                }
                continue
            attempt.call_wall_s = time.monotonic() - call_started
            attempt.raw_content = response.content[: int(self.config.llm.max_output_chars)]
            attempt.latency_s = response.wall_latency_s
            attempt.load_latency_s = response.load_latency_s
            attempt.prompt_tokens = response.prompt_tokens
            attempt.output_tokens = response.output_tokens
            try:
                extraction = LlmExtractionModel.model_validate_json(response.content)
                attempt.schema_valid = True
            except (ValidationError, ValueError) as exc:
                attempt.errors = [
                    self._plan_error(
                        "INVALID_EXTRACTION_SCHEMA",
                        f"extraction JSON does not match schema: {exc}",
                        repairable=True,
                    )
                ]
                attempts.append(attempt)
                current_feedback = {
                    "previous_plan_json": response.content,
                    "errors": [error.model_dump(mode="json") for error in attempt.errors],
                }
                continue
            validation_errors = self._validate_extraction(extraction, parsed, grounded)
            if validation_errors:
                attempt.errors = validation_errors
                attempts.append(attempt)
                current_feedback = {
                    "previous_plan_json": response.content,
                    "errors": [error.model_dump(mode="json") for error in validation_errors],
                }
                continue
            final_extraction = extraction
            attempt.semantic_valid = True
            attempts.append(attempt)
            break
        if final_extraction is None:
            last_errors = attempts[-1].errors if attempts else []
            generation = self._generation_stats(
                attempts,
                identity,
                semantic_valid_final=False,
                repair_count=repair_count,
                end_to_end_s=time.monotonic() - started,
            )
            return self._extraction_failure(
                request=request,
                trace_id=trace_id,
                error_code="MODEL_EXTRACTION_FAILED",
                error_message="extraction output remained invalid after bounded repair attempts",
                generation=generation,
                model_identity=identity,
                errors=last_errors,
            )
        generation = self._generation_stats(
            attempts,
            identity,
            semantic_valid_final=True,
            repair_count=repair_count,
            end_to_end_s=time.monotonic() - started,
        )
        self._progress(progress, "COMPLETED", 1.0, "referring expressions extracted")
        queries = (
            self._build_perception_queries(parsed, grounded)
            if graph is not None
            else self._build_perception_queries_from_parsed(parsed)
        )
        resolution_status = (
            grounded.expected_status
            if grounded is not None
            else ("NEEDS_CLARIFICATION" if not queries else "EXTRACTED")
        )
        resolved_refs = (
            [res.as_dict() for res in grounded.resolutions] if grounded is not None else []
        )
        constraints = list(grounded.constraints) if grounded is not None else []
        ambiguities = list(grounded.ambiguities) if grounded is not None else []
        reasons = list(grounded.reasons) if grounded is not None else []
        requires_perception = bool(
            any(res.status != "RESOLVED" for res in (grounded.resolutions if grounded else []))
            or resolution_status == "PERCEPTION_NEEDED"
        )
        result = ExtractionResultModel(
            request_id=str(request.request_id or ""),
            trace_id=trace_id,
            mode="EXTRACT_QUERIES",
            status="EXTRACTED",
            resolution_status=resolution_status,
            intent_family=final_extraction.intent_family,
            references=list(final_extraction.references),
            resolved_references=resolved_refs,
            constraints=constraints,
            perception_queries=queries,
            ambiguities=ambiguities,
            reasons=reasons,
            requires_perception=requires_perception,
            scene_id=str(graph.scene_id) if graph is not None else "",
            scene_version=int(graph.metadata.scene_version) if graph is not None else 0,
            reset_generation=int(graph.metadata.reset_generation) if graph is not None else 0,
            scene_source_mode=str(graph.metadata.source_mode or "") if graph is not None else "",
            model_identity=_identity_model(identity, self.config.llm.model),
            prompt_version=self.config.prompt.version,
            catalog_hash=self.catalog.content_hash,
            config_hash=self.config.config_hash,
            validation_report=ValidationReportModel(
                valid=True,
                expected_status="EXTRACTED",
                warnings=[],
                checks=[
                    "schema_validated",
                    "instruction_correspondence",
                    "constraint_preservation",
                ],
                catalog_hash=self.catalog.content_hash,
                prompt_version=self.config.prompt.version,
            ),
            generation=generation,
        )
        self._write_trace(result)
        return result

    def _plan_or_repair(
        self,
        request: PlanningRequest,
        *,
        mode: str,
        cancel: Any = None,
        progress: ProgressCallback | None = None,
    ) -> PlanResultModel:
        trace_id = new_trace_id()
        started = time.monotonic()
        instruction = str(request.instruction or "").strip()
        if not instruction:
            return self._failure_result(
                request=request,
                graph=None,
                state=None,
                mode=mode,
                trace_id=trace_id,
                error_code="INVALID_REQUEST",
                error_message="instruction must be non-empty",
            )
        graph, graph_error = self._parse_scene(request)
        if graph is None:
            return self._failure_result(
                request=request,
                graph=None,
                state=None,
                mode=mode,
                trace_id=trace_id,
                error_code="INVALID_SCENE_GRAPH",
                error_message=graph_error,
            )
        scene_errors = scene_graph_errors(
            graph, self.config, allow_recorded_scene=request.allow_recorded_scene
        )
        if scene_errors:
            self._progress(progress, "FAILED", 1.0, scene_errors[0].code)
            return self._failure_result(
                request=request,
                graph=graph,
                state=None,
                mode=mode,
                trace_id=trace_id,
                error_code=scene_errors[0].code,
                error_message=scene_errors[0].message,
                errors=scene_errors,
                expected_status="INFEASIBLE",
            )
        if request.expected_scene_version and int(request.expected_scene_version) != int(
            graph.metadata.scene_version
        ):
            return self._failure_result(
                request=request,
                graph=graph,
                state=None,
                mode=mode,
                trace_id=trace_id,
                error_code="SCENE_VERSION_MISMATCH",
                error_message=(
                    f"request expects scene_version {request.expected_scene_version}, "
                    f"scene graph is version {graph.metadata.scene_version}"
                ),
                errors=[
                    self._plan_error(
                        "SCENE_VERSION_MISMATCH",
                        "scene version does not match request expectation",
                        repairable=False,
                    )
                ],
            )
        if request.require_reset_generation and int(request.expected_reset_generation) != int(
            graph.metadata.reset_generation
        ):
            return self._failure_result(
                request=request,
                graph=graph,
                state=None,
                mode=mode,
                trace_id=trace_id,
                error_code="RESET_GENERATION_MISMATCH",
                error_message=(
                    f"request requires reset_generation {request.expected_reset_generation}, "
                    f"scene graph generation is {graph.metadata.reset_generation}"
                ),
                errors=[
                    self._plan_error(
                        "RESET_GENERATION_MISMATCH",
                        "reset generation does not match request expectation",
                        repairable=False,
                    )
                ],
            )
        try:
            holding, held_snapshot = parse_holding_state(request.holding_state_json)
        except ValueError as exc:
            return self._failure_result(
                request=request,
                graph=graph,
                state=None,
                mode=mode,
                trace_id=trace_id,
                error_code="HOLDING_STATE_INVALID",
                error_message=str(exc),
            )
        state = SymbolicState.from_graph(graph, holding, held_snapshot, self.config)
        self._progress(progress, "RESOLVING_OBJECTS", 0.05, "analyzing instruction")
        parsed = analyze_instruction(instruction, config=self.config)
        grounded = ground_instruction(parsed, graph, self.config)
        focus_ids: set[str] = set()
        for res in grounded.resolutions:
            focus_ids.update(res.object_ids)
            focus_ids.update(res.candidate_ids)
        focus_ids.update(grounded.target_ids)
        if grounded.destination:
            focus_ids.add(str(grounded.destination.get("object_id") or ""))
        focus_ids.update(grounded.protected_ids)
        focus_ids.update(grounded.obstruction_ids)
        focus_ids.discard("")
        scene_view = build_scene_llm_view(graph, self.config, focus_object_ids=focus_ids or None)

        # Deterministic unsafe/unsupported guard short-circuits before any LLM call.
        if parsed.unsafe_reasons or parsed.parse_failed:
            return self._deterministic_guard_result(
                request=request,
                graph=graph,
                state=state,
                grounded=grounded,
                mode=mode,
                trace_id=trace_id,
                progress=progress,
            )

        self._progress(progress, "RESOLVING_OBJECTS", 0.12, "checking coarse feasibility")
        if grounded.expected_status == "PLAN":
            feasibility = assess_feasibility(grounded, state, self.context)
            if feasibility.status != "PLAN":
                grounded.expected_status = feasibility.status
                grounded.reasons = list(feasibility.reasons)
                grounded.ambiguities = list(feasibility.ambiguities)
                grounded.perception_queries = list(feasibility.perception_queries)
                grounded.warnings = list(dict.fromkeys(grounded.warnings + feasibility.warnings))
        if (
            grounded.expected_status == "NEEDS_CLARIFICATION"
            and not request.allow_clarification_request
        ):
            grounded.expected_status = "INFEASIBLE"
            grounded.reasons = [
                "CLARIFICATION_NOT_ALLOWED: request requires clarification but clarification "
                "requests are disabled"
            ]
            grounded.ambiguities = [
                AmbiguityModel(
                    kind="unsafe_or_unsupported",
                    description=grounded.reasons[0],
                )
            ]

        # Deterministic ambiguity, missing-observation and coarse-infeasibility
        # guards are authoritative and never consult or accept an LLM plan.
        if grounded.expected_status != "PLAN":
            return self._deterministic_guard_result(
                request=request,
                graph=graph,
                state=state,
                grounded=grounded,
                mode=mode,
                trace_id=trace_id,
                progress=progress,
            )

        # Build grounded context.
        grounded_context = grounded.grounded_context()
        grounded_context["scene_version"] = int(graph.metadata.scene_version)
        grounded_context["reset_generation"] = int(graph.metadata.reset_generation)
        request_plan_schema = plan_json_schema(
            allowed_skills=self._allowed_skills_for_grounded(grounded),
            allowed_destinations=(
                {str(grounded.destination.get("kind"))}
                if grounded.destination
                else (
                    {"relative_object"} if grounded.parsed.action_kind == "arrange_order" else None
                )
            ),
        )

        identity: ModelIdentity | None = None
        try:
            identity = self.llm.model_identity()
        except LlmError as exc:
            self._progress(progress, "FAILED", 1.0, exc.code)
            return self._failure_result(
                request=request,
                graph=graph,
                state=state,
                mode=mode,
                trace_id=trace_id,
                error_code=exc.code,
                error_message=exc.message,
                expected_status=grounded.expected_status,
            )
        attempts: list[_AttemptRecord] = []
        generation = GenerationStatsModel(llm_called=True)
        repair_count = 0
        max_repairs = int(self.config.planning.max_repair_attempts)
        current_raw = ""
        current_plan: LlmPlanModel | None = None
        current_validation: PlanValidationResult | None = None
        current_errors: list[PlanValidationErrorModel] = []
        feedback_previous: dict[str, Any] | None = None
        validation_latency_total = 0.0
        generation_latency_total = 0.0
        repair_latency_total = 0.0
        semantic_valid_first = False
        schema_valid_first = False

        if mode == "REPAIR":
            raw_previous = str(request.previous_plan_json or "").strip()
            if not raw_previous:
                return self._failure_result(
                    request=request,
                    graph=graph,
                    state=state,
                    mode="REPAIR",
                    trace_id=trace_id,
                    error_code="INVALID_REQUEST",
                    error_message="REPAIR mode requires previous_plan_json",
                    generation=generation,
                    model_identity=identity,
                    expected_status=grounded.expected_status,
                )
            previous_attempt = _AttemptRecord(
                attempt_index=0,
                kind="provided_previous_plan",
                raw_content=raw_previous[: int(self.config.llm.max_output_chars)],
            )
            try:
                parsed_previous = LlmPlanModel.model_validate_json(raw_previous)
                previous_attempt.schema_valid = True
                previous_attempt.parsed_plan = parsed_previous.model_dump(mode="json")
            except (ValidationError, ValueError) as exc:
                parsed_previous = None
                previous_attempt.errors = [
                    self._plan_error(
                        "INVALID_PLAN_SCHEMA",
                        f"previous plan JSON does not match schema: {exc}",
                        repairable=True,
                    )
                ]
                previous_attempt.error_code = "INVALID_PLAN_SCHEMA"
                attempts.append(previous_attempt)
                current_errors = list(previous_attempt.errors)
            if parsed_previous is not None:
                validation_started = time.monotonic()
                previous_validation = validate_plan(parsed_previous, grounded, state, self.context)
                validation_latency_total += time.monotonic() - validation_started
                previous_attempt.errors = list(previous_validation.errors)
                previous_attempt.semantic_valid = bool(previous_validation.valid)
                previous_attempt.error_code = (
                    ""
                    if previous_validation.valid
                    else (previous_validation.errors[0].code if previous_validation.errors else "")
                )
                attempts.append(previous_attempt)
                current_plan = parsed_previous
                current_validation = previous_validation
                current_errors = list(previous_validation.errors)
                if request.failure_context.strip():
                    current_errors = current_errors + [
                        self._plan_error(
                            "EXTERNAL_FAILURE_CONTEXT",
                            request.failure_context.strip()[:400],
                            repairable=True,
                        )
                    ]
                if not current_errors:
                    # Previous plan is already valid; return without an LLM call.
                    generation = self._generation_stats(
                        attempts,
                        identity,
                        semantic_valid_final=True,
                        repair_count=0,
                        end_to_end_s=time.monotonic() - started,
                        validation_latency_s=validation_latency_total,
                    )
                    generation.llm_called = False
                    self._progress(progress, "COMPLETED", 1.0, "previous plan already valid")
                    return self._result_from_plan(
                        request=request,
                        graph=graph,
                        state=state,
                        grounded=grounded,
                        plan=parsed_previous,
                        validation=previous_validation,
                        identity=identity,
                        trace_id=trace_id,
                        mode="REPAIR",
                        generation=generation,
                    )
            feedback_previous = {
                "previous_plan_json": raw_previous,
                "errors": [error.model_dump(mode="json") for error in current_errors],
            }

        # Initial generation for PLAN mode or first repair attempt for REPAIR.
        initial_kind = "repair" if mode == "REPAIR" else "initial"
        first_call_needed = (
            mode == "PLAN"
            or (mode == "REPAIR" and current_plan is None)
            or (mode == "REPAIR" and bool(current_errors))
        )
        if first_call_needed:
            if mode == "REPAIR":
                repair_count = 1
            self._progress(progress, "GENERATING_PLAN", 0.2, "generating symbolic plan")
            if mode == "PLAN":
                call_messages = self._plan_messages(
                    scene_view=scene_view,
                    instruction=request.instruction,
                    grounded_context=grounded_context,
                    validate_feedback=None,
                )
            else:
                call_messages = self._plan_messages(
                    scene_view=scene_view,
                    instruction=request.instruction,
                    grounded_context=grounded_context,
                    validate_feedback=feedback_previous,
                )
            call_started_wall = time.monotonic()
            call_result = self._call_plan_llm(
                messages=call_messages,
                request=request,
                cancel=cancel,
                attempt_index=0 if mode == "PLAN" else 1,
                kind=initial_kind,
                first_llm_attempt=True,
                schema=request_plan_schema,
            )
            initial_call_wall = time.monotonic() - call_started_wall
            if isinstance(call_result, LlmError):
                call_result_attempt = _AttemptRecord(
                    attempt_index=0 if mode == "PLAN" else 1,
                    kind=initial_kind,
                    error_code=call_result.code,
                    error_message=call_result.message,
                    truncated=call_result.code == "TRUNCATED_OUTPUT",
                    raw_content=str((call_result.details or {}).get("content") or ""),
                    call_wall_s=initial_call_wall,
                )
                attempts.append(call_result_attempt)
                if mode == "REPAIR":
                    repair_latency_total += initial_call_wall
                call_result_attempt.errors = [
                    self._plan_error(
                        call_result.code,
                        call_result.message,
                        repairable=call_result.code in ("TRUNCATED_OUTPUT", "INVALID_RESPONSE"),
                    )
                ]
                generation = self._generation_stats(
                    attempts,
                    identity,
                    semantic_valid_final=False,
                    repair_count=repair_count,
                    end_to_end_s=time.monotonic() - started,
                    validation_latency_s=validation_latency_total,
                    generation_latency_s=initial_call_wall,
                )
                if call_result.code in _OPERATIONAL_ERROR_CODES or call_result.code not in (
                    "TRUNCATED_OUTPUT",
                    "INVALID_RESPONSE",
                ):
                    self._progress(
                        progress,
                        "CANCELLED" if call_result.code == "CANCELLED" else "FAILED",
                        1.0,
                        call_result.code,
                    )
                    return self._failure_result(
                        request=request,
                        graph=graph,
                        state=state,
                        mode=mode,
                        trace_id=trace_id,
                        error_code=call_result.code,
                        error_message=call_result.message,
                        errors=call_result_attempt.errors,
                        generation=generation,
                        model_identity=identity,
                        expected_status=grounded.expected_status,
                    )
                current_raw = call_result_attempt.raw_content
                current_plan = None
                current_validation = None
                current_errors = list(call_result_attempt.errors)
                feedback_previous = {
                    "previous_plan_json": current_raw,
                    "errors": [e.model_dump(mode="json") for e in current_errors],
                }
                schema_valid_first = False
                semantic_valid_first = False
            else:
                response, wall_s = call_result
                generation_latency_total += wall_s
                if mode == "REPAIR":
                    repair_latency_total += wall_s
                attempt = _AttemptRecord(
                    attempt_index=0 if mode == "PLAN" else 1,
                    kind=initial_kind,
                    raw_content=response.content,
                    latency_s=response.wall_latency_s,
                    load_latency_s=response.load_latency_s,
                    prompt_tokens=response.prompt_tokens,
                    output_tokens=response.output_tokens,
                    call_wall_s=wall_s,
                )
                current_raw = response.content
                parsed_plan, parse_errors = self._parse_plan_response(response)
                attempts.append(attempt)
                if parsed_plan is None:
                    attempt.errors = parse_errors
                    attempt.error_code = (
                        parse_errors[0].code if parse_errors else "INVALID_RESPONSE"
                    )
                    current_plan = None
                    current_validation = None
                    current_errors = parse_errors
                    schema_valid_first = False
                    semantic_valid_first = False
                    feedback_previous = {
                        "previous_plan_json": current_raw,
                        "errors": [e.model_dump(mode="json") for e in current_errors],
                    }
                else:
                    attempt.schema_valid = True
                    attempt.parsed_plan = parsed_plan.model_dump(mode="json")
                    current_plan = parsed_plan
                    schema_valid_first = True
                    self._progress(progress, "VALIDATING_PLAN", 0.55, "validating symbolic plan")
                    validation_started = time.monotonic()
                    validation = validate_plan(parsed_plan, grounded, state, self.context)
                    validation_latency_total += time.monotonic() - validation_started
                    current_validation = validation
                    attempt.semantic_valid = bool(validation.valid)
                    attempt.errors = list(validation.errors)
                    attempt.error_code = validation.errors[0].code if validation.errors else ""
                    current_errors = list(validation.errors)
                    semantic_valid_first = bool(validation.valid)
                    feedback_previous = {
                        "previous_plan_json": current_raw,
                        "errors": [e.model_dump(mode="json") for e in validation.errors],
                    }

        # Bounded repair loop.
        while True:
            if (
                current_plan is not None
                and current_validation is not None
                and current_validation.valid
            ):
                break
            if not current_errors:
                break
            repairable = [error for error in current_errors if error.repairable]
            if not repairable:
                break
            if repair_count >= max_repairs:
                break
            # Do not try to repair an unsafe/unsupported instruction.
            if parsed.unsafe_reasons or parsed.parse_failed:
                break
            if cancel is not None and hasattr(cancel, "is_set") and cancel.is_set():
                break
            repair_count += 1
            self._progress(
                progress,
                "REPAIRING_PLAN",
                min(0.85, 0.6 + 0.1 * repair_count),
                f"repair attempt {repair_count}",
            )
            repair_messages = self._plan_messages(
                scene_view=scene_view,
                instruction=request.instruction,
                grounded_context=grounded_context,
                validate_feedback=feedback_previous,
            )
            call_result = self._call_plan_llm(
                messages=repair_messages,
                request=request,
                cancel=cancel,
                attempt_index=repair_count,
                kind="repair",
                first_llm_attempt=False,
                schema=request_plan_schema,
            )
            if isinstance(call_result, LlmError):
                failed_attempt = _AttemptRecord(
                    attempt_index=repair_count,
                    kind="repair",
                    error_code=call_result.code,
                    error_message=call_result.message,
                    truncated=call_result.code == "TRUNCATED_OUTPUT",
                    raw_content=str((call_result.details or {}).get("content") or ""),
                    errors=[
                        self._plan_error(
                            call_result.code,
                            call_result.message,
                            repairable=True,
                        )
                    ],
                )
                attempts.append(failed_attempt)
                if call_result.code in _OPERATIONAL_ERROR_CODES or call_result.code not in (
                    "TRUNCATED_OUTPUT",
                    "INVALID_RESPONSE",
                ):
                    generation = self._generation_stats(
                        attempts,
                        identity,
                        semantic_valid_final=False,
                        repair_count=repair_count,
                        end_to_end_s=time.monotonic() - started,
                        validation_latency_s=validation_latency_total,
                        generation_latency_s=generation_latency_total,
                        repair_latency_s=repair_latency_total,
                    )
                    self._progress(
                        progress,
                        "CANCELLED" if call_result.code == "CANCELLED" else "FAILED",
                        1.0,
                        call_result.code,
                    )
                    return self._failure_result(
                        request=request,
                        graph=graph,
                        state=state,
                        mode=mode,
                        trace_id=trace_id,
                        error_code=call_result.code,
                        error_message=call_result.message,
                        errors=failed_attempt.errors,
                        generation=generation,
                        model_identity=identity,
                        expected_status=grounded.expected_status,
                    )
                current_plan = None
                current_validation = None
                current_errors = list(failed_attempt.errors)
                feedback_previous = {
                    "previous_plan_json": failed_attempt.raw_content,
                    "errors": [e.model_dump(mode="json") for e in current_errors],
                }
                continue
            response, wall_s = call_result
            generation_latency_total += wall_s
            repair_latency_total += wall_s
            attempt = _AttemptRecord(
                attempt_index=repair_count,
                kind="repair",
                raw_content=response.content,
                latency_s=response.wall_latency_s,
                load_latency_s=response.load_latency_s,
                prompt_tokens=response.prompt_tokens,
                output_tokens=response.output_tokens,
                call_wall_s=wall_s,
            )
            parsed_plan, parse_errors = self._parse_plan_response(response)
            attempts.append(attempt)
            if parsed_plan is None:
                attempt.errors = parse_errors
                attempt.error_code = parse_errors[0].code if parse_errors else "INVALID_RESPONSE"
                current_plan = None
                current_validation = None
                current_errors = parse_errors
                feedback_previous = {
                    "previous_plan_json": response.content,
                    "errors": [e.model_dump(mode="json") for e in current_errors],
                }
                continue
            attempt.schema_valid = True
            attempt.parsed_plan = parsed_plan.model_dump(mode="json")
            current_plan = parsed_plan
            current_raw = response.content
            self._progress(progress, "VALIDATING_PLAN", 0.85, "validating repaired plan")
            validation_started = time.monotonic()
            validation = validate_plan(parsed_plan, grounded, state, self.context)
            validation_latency_total += time.monotonic() - validation_started
            current_validation = validation
            attempt.semantic_valid = bool(validation.valid)
            attempt.errors = list(validation.errors)
            attempt.error_code = validation.errors[0].code if validation.errors else ""
            current_errors = list(validation.errors)
            feedback_previous = {
                "previous_plan_json": current_raw,
                "errors": [e.model_dump(mode="json") for e in validation.errors],
            }

        # Final outcome.
        if current_plan is not None and current_validation is not None and current_validation.valid:
            generation = self._generation_stats(
                attempts,
                identity,
                semantic_valid_final=True,
                repair_count=repair_count,
                end_to_end_s=time.monotonic() - started,
                validation_latency_s=validation_latency_total,
                generation_latency_s=generation_latency_total,
                repair_latency_s=repair_latency_total,
                schema_valid_first=schema_valid_first,
                semantic_valid_first=semantic_valid_first,
            )
            self._progress(progress, "COMPLETED", 1.0, "validated symbolic plan")
            return self._result_from_plan(
                request=request,
                graph=graph,
                state=state,
                grounded=grounded,
                plan=current_plan,
                validation=current_validation,
                identity=identity,
                trace_id=trace_id,
                mode=mode,
                generation=generation,
                attempts=attempts,
                schema_valid_first=schema_valid_first,
                semantic_valid_first=semantic_valid_first,
            )

        last_errors = (
            list(current_validation.errors)
            if current_validation is not None
            else list(current_errors)
        )
        generation = self._generation_stats(
            attempts,
            identity,
            semantic_valid_final=False,
            repair_count=repair_count,
            end_to_end_s=time.monotonic() - started,
            validation_latency_s=validation_latency_total,
            generation_latency_s=generation_latency_total,
            repair_latency_s=repair_latency_total,
            schema_valid_first=schema_valid_first,
            semantic_valid_first=semantic_valid_first,
        )
        last_report = (
            current_validation.report
            if current_validation is not None
            else ValidationReportModel(
                valid=False,
                expected_status=grounded.expected_status,
                errors=last_errors,
                checks=["schema_or_validation_failure"],
                catalog_hash=self.catalog.content_hash,
                prompt_version=self.config.prompt.version,
            )
        )
        if grounded.expected_status != "PLAN":
            # Deterministic guard outcome is authoritative and non-executable;
            # the invalid model output is never accepted or exposed as steps.
            generation.deterministic_fallback_used = True
            fallback = self._deterministic_outcome_result(
                request=request,
                graph=graph,
                state=state,
                grounded=grounded,
                mode=mode,
                trace_id=trace_id,
                identity=identity,
                generation=generation,
                validation_report=last_report,
            )
            self._progress(progress, "COMPLETED", 1.0, f"deterministic {grounded.expected_status}")
            return fallback
        self._progress(progress, "FAILED", 1.0, "planning failed validation")
        return self._failure_result(
            request=request,
            graph=graph,
            state=state,
            mode=mode,
            trace_id=trace_id,
            error_code="MODEL_PLANNING_FAILED",
            error_message=(
                "model output remained deterministically invalid after "
                f"{repair_count} repair attempt(s): "
                + "; ".join(f"{e.code}: {e.message}" for e in last_errors[:4])
            ),
            errors=last_errors,
            generation=generation,
            model_identity=identity,
            expected_status=grounded.expected_status,
            prompt_version=self.config.prompt.version,
        )

    # ------------------------------------------------------------- LLM helpers
    def _effective_timeout(self, request: PlanningRequest) -> float:
        if request.timeout_s and request.timeout_s > 0.0:
            return min(float(request.timeout_s), float(self.config.llm.timeout_s))
        return float(self.config.llm.timeout_s)

    def _plan_messages(
        self,
        *,
        scene_view: dict[str, Any],
        instruction: str,
        grounded_context: dict[str, Any],
        validate_feedback: dict[str, Any] | None,
    ) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": build_system_prompt(self.config, self.catalog)},
            {
                "role": "user",
                "content": build_plan_user_message(
                    scene_view=scene_view,
                    instruction=instruction,
                    grounded_context=grounded_context,
                    validate_feedback=validate_feedback,
                ),
            },
        ]

    def _extraction_messages(
        self, instruction: str, *, validate_feedback: dict[str, Any] | None
    ) -> list[dict[str, str]]:
        return [
            {
                "role": "system",
                "content": build_extraction_system_prompt(self.config, self.catalog),
            },
            {
                "role": "user",
                "content": build_extraction_user_message(
                    instruction=instruction, validate_feedback=validate_feedback
                ),
            },
        ]

    def _call_plan_llm(
        self,
        *,
        messages: list[dict[str, str]],
        request: PlanningRequest,
        cancel: Any,
        attempt_index: int,
        kind: str,
        first_llm_attempt: bool,
        schema: dict[str, Any] | None = None,
    ) -> tuple[LlmResponse, float] | LlmError:
        started = time.monotonic()
        try:
            response = self.llm.chat_structured(
                messages,
                schema or self._plan_schema,
                timeout_s=self._effective_timeout(request),
                cancel=cancel,
            )
            return response, time.monotonic() - started
        except LlmError as exc:
            return exc

    def _parse_plan_response(
        self, response: LlmResponse
    ) -> tuple[LlmPlanModel | None, list[PlanValidationErrorModel]]:
        try:
            raw = json.loads(response.content)
        except json.JSONDecodeError as exc:
            return None, [
                self._plan_error(
                    "INVALID_JSON_RESPONSE",
                    f"model response is not valid JSON: {exc}",
                    repairable=True,
                )
            ]
        try:
            plan = LlmPlanModel.model_validate(raw)
            return self._normalize_plan_constraints(plan), []
        except ValidationError as exc:
            return None, [
                self._plan_error(
                    "INVALID_PLAN_SCHEMA",
                    f"model response does not match the strict plan schema: {exc}",
                    repairable=True,
                )
            ]
        except (ValueError, TypeError) as exc:
            return None, [
                self._plan_error(
                    "INVALID_PLAN_SCHEMA",
                    f"model response does not match the strict plan schema: {exc}",
                    repairable=True,
                )
            ]

    @staticmethod
    def _normalize_plan_constraints(plan: LlmPlanModel) -> LlmPlanModel:
        """Remove a redundant container ID from place_in_container.object_ids.

        The container is already represented by ``object_id``; some compact
        models repeat it in ``object_ids``. Normalization is deterministic and
        only drops the exact container ID, never target objects or other IDs.
        """

        changed = False
        normalized_constraints: list[Any] = []
        for constraint in plan.constraints:
            if (
                constraint.kind == "place_in_container"
                and constraint.object_id in constraint.object_ids
                and len(constraint.object_ids) > 1
            ):
                remaining = [oid for oid in constraint.object_ids if oid != constraint.object_id]
                normalized_constraints.append(
                    make_constraint(
                        "place_in_container", object_ids=remaining, object_id=constraint.object_id
                    )
                )
                changed = True
            else:
                normalized_constraints.append(constraint)
        if not changed:
            return plan
        return plan.model_copy(update={"constraints": normalized_constraints})

    def _generation_stats(
        self,
        attempts: list[_AttemptRecord],
        identity: ModelIdentity | None,
        *,
        semantic_valid_final: bool,
        repair_count: int,
        end_to_end_s: float,
        validation_latency_s: float = 0.0,
        generation_latency_s: float = 0.0,
        repair_latency_s: float = 0.0,
        schema_valid_first: bool | None = None,
        semantic_valid_first: bool | None = None,
    ) -> GenerationStatsModel:
        llm_attempts = [
            attempt for attempt in attempts if attempt.kind not in ("provided_previous_plan",)
        ]
        if schema_valid_first is None:
            schema_valid_first = bool(llm_attempts and llm_attempts[0].schema_valid)
        if semantic_valid_first is None:
            semantic_valid_first = bool(llm_attempts and llm_attempts[0].semantic_valid)
        total_gen = generation_latency_s or sum(attempt.call_wall_s for attempt in llm_attempts)
        repair_latency = repair_latency_s or sum(
            attempt.call_wall_s for attempt in llm_attempts if attempt.kind == "repair"
        )
        truncated = sum(1 for attempt in attempts if attempt.truncated)
        failures = sum(
            1
            for attempt in llm_attempts
            if attempt.error_code
            and attempt.error_code
            in (
                "OLLAMA_UNAVAILABLE",
                "MODEL_UNAVAILABLE",
                "MODEL_DIGEST_MISMATCH",
                "REQUEST_TIMEOUT",
                "CANCELLED",
                "NETWORK_ERROR",
                "HTTP_ERROR",
                "SERVER_ERROR",
                "UNEXPECTED_API_RESPONSE",
                "INVALID_RESPONSE",
            )
        )
        repair_success = bool(
            semantic_valid_final
            and repair_count > 0
            and llm_attempts
            and not llm_attempts[0].semantic_valid
        )
        return GenerationStatsModel(
            llm_called=bool(llm_attempts),
            total_calls=len(llm_attempts),
            schema_valid_first=bool(schema_valid_first),
            semantic_valid_first=bool(semantic_valid_first),
            semantic_valid_final=bool(semantic_valid_final),
            repair_count=int(repair_count),
            repair_success=repair_success,
            prompt_tokens=sum(attempt.prompt_tokens for attempt in llm_attempts),
            output_tokens=sum(attempt.output_tokens for attempt in llm_attempts),
            truncated_responses=truncated,
            generation_failures=failures,
            model_load_latency_s=max(
                (attempt.load_latency_s for attempt in llm_attempts), default=0.0
            ),
            generation_latency_s=total_gen,
            repair_latency_s=repair_latency,
            validation_latency_s=validation_latency_s,
            end_to_end_latency_s=end_to_end_s,
            attempts=[attempt.as_dict() for attempt in attempts],
        )

    # ---------------------------------------------------------- deterministic
    def _deterministic_guard_result(
        self,
        *,
        request: PlanningRequest,
        graph: SceneGraphModel,
        state: SymbolicState,
        grounded: GroundedIntent,
        mode: str,
        trace_id: str,
        progress: ProgressCallback | None,
    ) -> PlanResultModel:
        status = str(grounded.expected_status or "INFEASIBLE")
        if status not in ("NEEDS_CLARIFICATION", "PERCEPTION_NEEDED", "INFEASIBLE"):
            status = "INFEASIBLE"
        reasons = list(grounded.reasons)
        ambiguities = list(grounded.ambiguities)
        perception_queries = list(grounded.perception_queries)
        if status == "INFEASIBLE" and not reasons:
            reasons = ["UNSAFE_OR_UNSUPPORTED_INSTRUCTION: request rejected by deterministic guard"]
        if status == "INFEASIBLE" and not ambiguities:
            ambiguities = [AmbiguityModel(kind="unsafe_or_unsupported", description=reasons[0])]
        if status == "PERCEPTION_NEEDED":
            if not perception_queries:
                perception_queries = ["inventory"]
            if not ambiguities:
                ambiguities = [
                    AmbiguityModel(
                        kind="missing_object",
                        description=reasons[0] if reasons else "observation required",
                    )
                ]
        if status == "NEEDS_CLARIFICATION" and not ambiguities:
            ambiguities = [
                AmbiguityModel(
                    kind="underspecified_destination",
                    description=reasons[0] if reasons else "clarification required",
                    question="Please clarify the request.",
                )
            ]
            if not reasons:
                reasons = [ambiguities[0].description]
        report = ValidationReportModel(
            valid=True,
            expected_status=status,
            errors=[],
            warnings=list(grounded.warnings),
            checks=["deterministic_guard_no_llm"],
            catalog_hash=self.catalog.content_hash,
            prompt_version=self.config.prompt.version,
            deterministic_guard={
                "intent_family": grounded.intent_family,
                "expected_status": status,
                "grounded_reasons": reasons,
                "expected_candidates": [list(a.candidate_object_ids) for a in ambiguities],
            },
        )
        result = PlanResultModel(
            request_id=str(request.request_id or ""),
            trace_id=trace_id,
            mode=mode,
            status=PlanStatus(status),
            objective=sanitize_untrusted_text(request.instruction, max_chars=200),
            ambiguities=ambiguities,
            steps=[],
            goal_predicates=[],
            constraints=[],
            reasons=reasons,
            perception_queries=perception_queries,
            references=[res.as_dict() for res in grounded.resolutions],
            resolution=grounded.grounded_context(),
            scene_id=graph.scene_id,
            scene_version=int(graph.metadata.scene_version),
            reset_generation=int(graph.metadata.reset_generation),
            scene_source_mode=str(graph.metadata.source_mode or ""),
            holding_state_source=state.holding.source,
            model_identity=ModelIdentityModel(
                name=self.config.llm.model,
                digest=self.config.llm.expected_digest,
                endpoint=self.config.llm.endpoint,
            ),
            prompt_version=self.config.prompt.version,
            catalog_hash=self.catalog.content_hash,
            config_hash=self.config.config_hash,
            validation_report=report,
            generation=GenerationStatsModel(llm_called=False),
            error_code="",
            error_message="",
        )
        self._write_trace(result)
        self._progress(progress, "COMPLETED", 1.0, f"deterministic {status}")
        return result

    def _result_from_plan(
        self,
        *,
        request: PlanningRequest,
        graph: SceneGraphModel,
        state: SymbolicState,
        grounded: GroundedIntent,
        plan: LlmPlanModel,
        validation: PlanValidationResult,
        identity: ModelIdentity | None,
        trace_id: str,
        mode: str,
        generation: GenerationStatsModel,
        attempts: list[_AttemptRecord] | None = None,
        schema_valid_first: bool | None = None,
        semantic_valid_first: bool | None = None,
    ) -> PlanResultModel:
        if attempts is not None:
            generation = generation.model_copy(
                update={"attempts": [attempt.as_dict() for attempt in attempts]}
            )
        result = PlanResultModel(
            request_id=str(request.request_id or ""),
            trace_id=trace_id,
            mode=mode,
            status=PlanStatus(str(plan.status)),
            objective=plan.objective,
            ambiguities=list(plan.ambiguities),
            steps=list(plan.steps),
            goal_predicates=list(plan.goal_predicates),
            constraints=list(plan.constraints),
            reasons=list(plan.reasons),
            perception_queries=list(plan.perception_queries),
            references=[res.as_dict() for res in grounded.resolutions],
            resolution=grounded.grounded_context(),
            scene_id=graph.scene_id,
            scene_version=int(graph.metadata.scene_version),
            reset_generation=int(graph.metadata.reset_generation),
            scene_source_mode=str(graph.metadata.source_mode or ""),
            holding_state_source=state.holding.source,
            model_identity=_identity_model(identity, self.config.llm.model),
            prompt_version=self.config.prompt.version,
            catalog_hash=self.catalog.content_hash,
            config_hash=self.config.config_hash,
            validation_report=validation.report,
            generation=generation,
        )
        self._write_trace(result)
        return result

    def _deterministic_outcome_result(
        self,
        *,
        request: PlanningRequest,
        graph: SceneGraphModel,
        state: SymbolicState,
        grounded: GroundedIntent,
        mode: str,
        trace_id: str,
        identity: ModelIdentity | None,
        generation: GenerationStatsModel,
        validation_report: ValidationReportModel,
    ) -> PlanResultModel:
        status = grounded.expected_status
        ambiguities = (
            list(grounded.ambiguities)
            if status in ("NEEDS_CLARIFICATION", "PERCEPTION_NEEDED", "INFEASIBLE")
            else []
        )
        reasons = list(grounded.reasons)
        if not reasons and status == "NEEDS_CLARIFICATION":
            reasons = [a.description for a in grounded.ambiguities]
        result = PlanResultModel(
            request_id=str(request.request_id or ""),
            trace_id=trace_id,
            mode=mode,
            status=PlanStatus(status),
            objective=sanitize_untrusted_text(request.instruction, max_chars=200),
            ambiguities=ambiguities,
            steps=[],
            goal_predicates=[],
            constraints=[],
            reasons=reasons,
            perception_queries=list(grounded.perception_queries),
            references=[res.as_dict() for res in grounded.resolutions],
            resolution=grounded.grounded_context(),
            scene_id=graph.scene_id,
            scene_version=int(graph.metadata.scene_version),
            reset_generation=int(graph.metadata.reset_generation),
            scene_source_mode=str(graph.metadata.source_mode or ""),
            holding_state_source=state.holding.source,
            model_identity=_identity_model(identity, self.config.llm.model),
            prompt_version=self.config.prompt.version,
            catalog_hash=self.catalog.content_hash,
            config_hash=self.config.config_hash,
            validation_report=validation_report,
            generation=generation,
            error_code="",
            error_message=(
                "deterministic guard outcome returned after model output failed validation"
            ),
        )
        self._write_trace(result)
        return result

    # ------------------------------------------------------------- extraction
    def _validate_extraction(
        self,
        extraction: LlmExtractionModel,
        parsed: ParsedInstruction,
        grounded: GroundedIntent | None,
    ) -> list[PlanValidationErrorModel]:
        errors: list[PlanValidationErrorModel] = []
        if extraction.status != "EXTRACTED":
            errors.append(
                self._plan_error(
                    "EXTRACTION_STATUS_MISMATCH",
                    "instruction is parsable into supported referring expressions; "
                    "expected status EXTRACTED",
                    repairable=True,
                )
            )
            return errors
        instruction_tokens = self._content_tokens(parsed.normalized)
        expected_refs = self._expected_extraction_reference_keys(parsed)
        allowed_keys: set[tuple[Any, ...]] = set(expected_refs["top_level"])
        allowed_keys.update(expected_refs["nested"])
        expected_keys: set[tuple[Any, ...]] = set(expected_refs["top_level"])
        seen_keys: set[tuple[Any, ...]] = set()
        for index, ref in enumerate(extraction.references):
            phrase_tokens = self._content_tokens(ref.phrase)
            if not phrase_tokens or not phrase_tokens <= instruction_tokens:
                errors.append(
                    self._plan_error(
                        "EXTRACTION_REFERENCE_NOT_IN_INSTRUCTION",
                        f"reference {index} phrase {ref.phrase!r} does not correspond to "
                        "tokens in the instruction",
                        repairable=True,
                    )
                )
            try:
                key = self._llm_reference_key(ref)
            except ValueError as exc:
                errors.append(
                    self._plan_error(
                        "EXTRACTION_REFERENCE_UNSUPPORTED",
                        f"reference {index} ({ref.phrase!r}) is invalid: {exc}",
                        repairable=True,
                    )
                )
                continue
            if key not in allowed_keys:
                errors.append(
                    self._plan_error(
                        "EXTRACTION_REFERENCE_MISMATCH",
                        f"reference {index} ({ref.phrase!r}) does not match any supported "
                        "expression in the instruction",
                        repairable=True,
                    )
                )
            seen_keys.add(key)
        missing = expected_keys - seen_keys
        if missing:
            errors.append(
                self._plan_error(
                    "EXTRACTION_REFERENCE_OMISSION",
                    f"missing {len(missing)} referring expression(s) from the instruction; "
                    "include every target, destination, reference, protected object and "
                    "obstruction expression",
                    repairable=True,
                )
            )
        expected_constraint_kinds = self._expected_constraint_kinds(parsed)
        plan_constraint_kinds = {constraint.kind for constraint in extraction.constraints}
        if expected_constraint_kinds != plan_constraint_kinds:
            errors.append(
                self._plan_error(
                    "EXTRACTION_CONSTRAINT_MISMATCH",
                    f"extracted constraint kinds {sorted(plan_constraint_kinds)} do not match "
                    f"instruction constraints {sorted(expected_constraint_kinds)}",
                    repairable=True,
                )
            )
        for constraint in extraction.constraints:
            if constraint.kind in ("order_by_size", "stack_order"):
                if constraint.order != parsed.order or (
                    constraint.arrangement
                    and parsed.arrangement
                    and constraint.arrangement != parsed.arrangement
                ):
                    errors.append(
                        self._plan_error(
                            "EXTRACTION_CONSTRAINT_MISMATCH",
                            f"constraint {constraint.kind} must preserve order "
                            f"{parsed.order!r} and arrangement {parsed.arrangement!r}",
                            repairable=True,
                        )
                    )
            if constraint.kind == "preserve_relation" and parsed.preserve_relations:
                relations = {spec.relation for spec in parsed.preserve_relations}
                if constraint.relation not in relations:
                    errors.append(
                        self._plan_error(
                            "EXTRACTION_CONSTRAINT_MISMATCH",
                            f"preserve_relation must keep relation(s) {sorted(relations)}",
                            repairable=True,
                        )
                    )
            if constraint.kind == "move_all_matching" and parsed.target_ref is not None:
                if (
                    constraint.color
                    and normalize_color(constraint.color) != parsed.target_ref.color
                ):
                    errors.append(
                        self._plan_error(
                            "EXTRACTION_CONSTRAINT_MISMATCH",
                            f"move_all_matching color must be {parsed.target_ref.color!r}",
                            repairable=True,
                        )
                    )
            for phrase in [
                *constraint.object_phrases,
                constraint.destination_phrase,
            ]:
                if not phrase:
                    continue
                tokens = self._content_tokens(phrase)
                if tokens and not tokens <= instruction_tokens:
                    errors.append(
                        self._plan_error(
                            "EXTRACTION_CONSTRAINT_NOT_IN_INSTRUCTION",
                            f"constraint phrase {phrase!r} does not correspond to the instruction",
                            repairable=True,
                        )
                    )
        if grounded is not None and grounded.intent_family and parsed.intent_family:
            # Deterministic family is authoritative; model label is advisory only,
            # but a model claiming an unrelated unsupported intent is rejected.
            normalized = normalize_text(extraction.intent_family)
            if not normalized:
                errors.append(
                    self._plan_error(
                        "EXTRACTION_INTENT_MISSING",
                        "intent_family must be a non-empty string",
                        repairable=True,
                    )
                )
        return errors

    @staticmethod
    def _content_tokens(text: str) -> set[str]:
        stop = {
            "the",
            "a",
            "an",
            "of",
            "to",
            "in",
            "on",
            "into",
            "and",
            "or",
            "for",
            "with",
            "up",
            "then",
            "it",
            "them",
            "from",
            "other",
            "objects",
        }
        tokens = {
            tok.strip(".,;:!?") for tok in normalize_text(text).split() if tok.strip(".,;:!?")
        }
        return {tok for tok in tokens if tok not in stop and len(tok) >= 2}

    def _expected_extraction_reference_keys(
        self, parsed: ParsedInstruction
    ) -> dict[str, set[tuple[Any, ...]]]:
        top_level: list[ReferenceExpression] = []
        if parsed.target_ref is not None:
            top_level.append(parsed.target_ref)
        if parsed.destination_ref is not None:
            top_level.append(parsed.destination_ref)
        top_level.extend(parsed.protected_refs)
        for spec in parsed.preserve_relations:
            top_level.extend([spec.subject, spec.object])
        top_level.extend(parsed.prohibited_refs)
        if parsed.obstruction_ref is not None:
            top_level.append(parsed.obstruction_ref)
        elif parsed.obstruction_target_ref is not None:
            top_level.append(parsed.obstruction_target_ref)
        top_keys = {self._reference_key(expr) for expr in top_level}
        nested: set[tuple[Any, ...]] = set()
        for expr in parsed.references:
            nested.add(self._reference_key(expr))
            if expr.spatial_reference is not None:
                nested.add(self._reference_key(expr.spatial_reference))
            if expr.obstruction_target is not None:
                nested.add(self._reference_key(expr.obstruction_target))
        nested -= top_keys
        return {"top_level": top_keys, "nested": nested}

    @staticmethod
    def _reference_key(expr: ReferenceExpression) -> tuple[Any, ...]:
        spatial: Any | None = None
        if expr.spatial_reference is not None:
            spatial = (
                expr.spatial_relation,
                PlanningService._reference_key(expr.spatial_reference),
            )
        elif expr.spatial_relation:
            spatial = expr.spatial_relation
        obstruction = (
            PlanningService._reference_key(expr.obstruction_target)
            if expr.obstruction_target is not None
            else None
        )
        return (
            expr.role,
            normalize_text(expr.category or ""),
            normalize_color(expr.color) or "",
            expr.size or "",
            expr.quantifier,
            int(expr.count or 0),
            expr.destination_kind or "",
            spatial,
            obstruction,
        )

    def _llm_reference_key(self, ref: Any) -> tuple[Any, ...]:
        spatial: Any | None = None
        if ref.spatial_reference:
            if not ref.spatial_relation:
                raise ValueError("spatial_reference requires spatial_relation")
            nested = parse_reference_phrase(ref.spatial_reference, "reference")
            spatial = (ref.spatial_relation, self._reference_key(nested))
        elif ref.spatial_relation:
            if ref.role == "destination" and ref.destination_kind == "relative_object":
                spatial = ref.spatial_relation
            else:
                raise ValueError("spatial_relation requires spatial_reference")
        obstruction = None
        if ref.obstruction_target:
            nested_target = parse_reference_phrase(ref.obstruction_target, "obstruction_target")
            obstruction = self._reference_key(nested_target)
        return (
            ref.role,
            normalize_text(ref.category or ""),
            normalize_color(ref.color) or "",
            ref.size or "",
            ref.quantifier,
            int(ref.count or 0),
            ref.destination_kind or "",
            spatial,
            obstruction,
        )

    @staticmethod
    def _expected_constraint_kinds(parsed: ParsedInstruction) -> set[str]:
        kinds: set[str] = set()
        if parsed.protected_refs:
            kinds.add("do_not_move")
        if parsed.target_quantifier_all and parsed.action_kind in (
            "pick_place",
            "multi_move",
            "push",
            "obstruction",
        ):
            kinds.add("move_all_matching")
        if parsed.preserve_relations:
            kinds.add("preserve_relation")
        if parsed.destination_kind == "container" and parsed.destination_ref is not None:
            kinds.add("place_in_container")
        if parsed.action_kind == "stack_order":
            kinds.add("stack_order")
        if parsed.action_kind == "arrange_order":
            kinds.add("order_by_size")
        if parsed.prohibited_refs:
            kinds.add("prohibit_destination")
        return kinds

    def _build_perception_queries_from_parsed(self, parsed: ParsedInstruction) -> list[str]:
        queries: list[str] = []
        for expr in [
            parsed.target_ref,
            parsed.destination_ref,
            *parsed.protected_refs,
            *parsed.prohibited_refs,
            *(spec.subject for spec in parsed.preserve_relations),
            *(spec.object for spec in parsed.preserve_relations),
            parsed.obstruction_target_ref,
        ]:
            if expr is None:
                continue
            queries.append(category_query_phrase(expr))
        return self._bounded_queries(queries)

    def _build_perception_queries(
        self, parsed: ParsedInstruction, grounded: GroundedIntent
    ) -> list[str]:
        queries = self._build_perception_queries_from_parsed(parsed)
        for res in grounded.resolutions:
            if res.status != "RESOLVED" and res.perception_query:
                queries.append(res.perception_query)
        return self._bounded_queries(queries)

    def _bounded_queries(self, queries: list[str]) -> list[str]:
        result: list[str] = []
        seen: set[str] = set()
        for raw in queries:
            query = " ".join(str(raw or "").split())[: int(self.config.planning.max_query_chars)]
            query = query.strip(" .,;:")
            if not query:
                continue
            key = query.lower()
            if key in seen:
                continue
            seen.add(key)
            result.append(query)
            if len(result) >= int(self.config.planning.max_perception_queries):
                break
        return result

    def _extraction_result_from_deterministic(
        self,
        *,
        request: PlanningRequest,
        graph: SceneGraphModel | None,
        parsed: ParsedInstruction,
        grounded: GroundedIntent | None,
        trace_id: str,
        status: str,
        reasons: list[str],
        generation: GenerationStatsModel,
        validation_errors: list[PlanValidationErrorModel],
    ) -> ExtractionResultModel:
        result = ExtractionResultModel(
            request_id=str(request.request_id or ""),
            trace_id=trace_id,
            mode="EXTRACT_QUERIES",
            status=status,
            resolution_status="INFEASIBLE",
            intent_family=parsed.intent_family or "unsupported",
            references=[],
            resolved_references=(
                [res.as_dict() for res in grounded.resolutions] if grounded is not None else []
            ),
            constraints=[],
            perception_queries=[],
            ambiguities=(list(grounded.ambiguities) if grounded is not None else []),
            reasons=reasons,
            requires_perception=False,
            scene_id=str(graph.scene_id) if graph is not None else "",
            scene_version=int(graph.metadata.scene_version) if graph is not None else 0,
            reset_generation=int(graph.metadata.reset_generation) if graph is not None else 0,
            scene_source_mode=str(graph.metadata.source_mode or "") if graph is not None else "",
            model_identity=ModelIdentityModel(
                name=self.config.llm.model,
                digest=self.config.llm.expected_digest,
                endpoint=self.config.llm.endpoint,
            ),
            prompt_version=self.config.prompt.version,
            catalog_hash=self.catalog.content_hash,
            config_hash=self.config.config_hash,
            validation_report=ValidationReportModel(
                valid=True,
                expected_status="INFEASIBLE",
                errors=validation_errors,
                checks=["deterministic_guard_short_circuit"],
                catalog_hash=self.catalog.content_hash,
                prompt_version=self.config.prompt.version,
            ),
            generation=generation,
        )
        self._write_trace(result)
        return result

    def _extraction_failure(
        self,
        *,
        request: PlanningRequest,
        trace_id: str,
        error_code: str,
        error_message: str,
        generation: GenerationStatsModel | None = None,
        model_identity: ModelIdentity | None = None,
        errors: list[PlanValidationErrorModel] | None = None,
    ) -> ExtractionResultModel:
        result = ExtractionResultModel(
            request_id=str(request.request_id or ""),
            trace_id=trace_id,
            mode="EXTRACT_QUERIES",
            status="PLANNING_FAILED",
            resolution_status="FAILED",
            model_identity=_identity_model(model_identity, self.config.llm.model),
            prompt_version=self.config.prompt.version,
            catalog_hash=self.catalog.content_hash,
            config_hash=self.config.config_hash,
            validation_report=ValidationReportModel(
                valid=False,
                errors=list(errors or []),
                checks=["failure_boundary"],
                catalog_hash=self.catalog.content_hash,
                prompt_version=self.config.prompt.version,
            ),
            generation=generation or GenerationStatsModel(),
            error_code=error_code,
            error_message=error_message,
        )
        self._write_trace(result)
        return result

    def _extraction_to_plan_result(self, result: ExtractionResultModel) -> PlanResultModel:
        status = PlanStatus.PLANNING_FAILED
        if result.status == "EXTRACTED" and result.resolution_status in {
            "PLAN",
            "NEEDS_CLARIFICATION",
            "PERCEPTION_NEEDED",
            "INFEASIBLE",
        }:
            status = PlanStatus(result.resolution_status)
        elif result.status == "INFEASIBLE":
            status = PlanStatus.INFEASIBLE
        draft = {
            "request_id": result.request_id,
            "trace_id": result.trace_id,
            "mode": result.mode,
            "status": status.value,
            "objective": "",
            "ambiguities": [a.model_dump(mode="json") for a in result.ambiguities],
            "steps": [],
            "goal_predicates": [],
            "constraints": [c.model_dump(mode="json") for c in result.constraints],
            "reasons": list(result.reasons),
            "perception_queries": list(result.perception_queries),
            "references": list(result.resolved_references),
            "resolution": {"extraction_status": result.status},
            "scene_id": result.scene_id,
            "scene_version": result.scene_version,
            "reset_generation": result.reset_generation,
            "scene_source_mode": result.scene_source_mode,
            "model_identity": result.model_identity.model_dump(mode="json"),
            "prompt_version": result.prompt_version,
            "catalog_hash": result.catalog_hash,
            "config_hash": result.config_hash,
            "validation_report": result.validation_report.model_dump(mode="json"),
            "generation": result.generation.model_dump(mode="json"),
            "error_code": result.error_code,
            "error_message": result.error_message,
        }
        return PlanResultModel.model_validate(draft)


__all__ = [
    "PlanningRequest",
    "PlanningService",
    "new_trace_id",
]
