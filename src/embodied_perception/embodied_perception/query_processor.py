"""Query normalization, canonicalization, token-limit enforcement, and batching."""

from __future__ import annotations

import re
from typing import Any

from .configuration import PerceptionConfig
from .types import (
    MODE_INVENTORY,
    MODE_TARGETED,
    PerceptionError,
    ProcessedQuery,
    QueryBatch,
    QueryPlan,
)


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


class QueryProcessor:
    """Formats Grounding DINO prompts and maps predictions to requested phrases."""

    def __init__(self, config: PerceptionConfig, tokenizer: Any | None = None) -> None:
        self.config = config
        self.tokenizer = tokenizer

    def attach_tokenizer(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer

    def _token_count(self, text: str) -> int:
        if self.tokenizer is not None:
            encoded = self.tokenizer(
                text,
                add_special_tokens=True,
                return_attention_mask=False,
                return_token_type_ids=False,
            )
            input_ids = encoded.get("input_ids", [])
            if input_ids and isinstance(input_ids[0], list):
                return len(input_ids[0])
            return len(input_ids)
        # Fallback token estimate is only for configuration validation before
        # the real tokenizer is attached; inference always uses the tokenizer.
        return len(text.split()) + 2

    def process(
        self,
        *,
        mode: str,
        queries: list[str] | None,
        box_threshold_override: float | None = None,
        text_threshold_override: float | None = None,
    ) -> QueryPlan:
        mode_norm = str(mode or "").strip().upper()
        if mode_norm not in (MODE_INVENTORY, MODE_TARGETED):
            raise PerceptionError(
                "INVALID_MODE",
                f"perception mode must be INVENTORY or TARGETED, got {mode!r}",
                stage="query_processing",
            )
        raw_queries = list(queries or [])
        if mode_norm == MODE_INVENTORY and not raw_queries:
            raw_queries = list(self.config.inventory_vocabulary)
        if not raw_queries:
            raise PerceptionError(
                "INVALID_QUERY",
                "TARGETED mode requires at least one query phrase",
                stage="query_processing",
            )
        if len(raw_queries) > self.config.query.max_queries_per_request:
            raise PerceptionError(
                "INVALID_QUERY",
                f"query count {len(raw_queries)} exceeds maximum "
                f"{self.config.query.max_queries_per_request}",
                stage="query_processing",
            )
        requested = tuple(str(q) for q in raw_queries)
        seen: set[str] = set()
        duplicates: list[str] = []
        processed: list[ProcessedQuery] = []
        for index, original in enumerate(raw_queries):
            if not isinstance(original, str):
                raise PerceptionError(
                    "INVALID_QUERY",
                    f"query {index} is not a string",
                    stage="query_processing",
                )
            normalized = _normalize_whitespace(original)
            if not normalized:
                raise PerceptionError(
                    "INVALID_QUERY", f"query {index} is empty", stage="query_processing"
                )
            if len(normalized) > self.config.query.max_query_chars:
                raise PerceptionError(
                    "INVALID_QUERY",
                    f"query {index} exceeds maximum length {self.config.query.max_query_chars}",
                    stage="query_processing",
                )
            comparison = normalized.lower() if self.config.query.lowercase else normalized
            if self.config.query.drop_duplicate_queries and comparison in seen:
                duplicates.append(original)
                continue
            seen.add(comparison)
            canonical, matched_phrase, requested_color = self.config.categories.canonical_for_text(
                normalized
            )
            formatted = normalized
            if self.config.query.lowercase:
                formatted = formatted.lower()
            formatted = formatted.rstrip(" .;,")
            if not formatted:
                raise PerceptionError(
                    "INVALID_QUERY",
                    f"query {index} contains no usable text",
                    stage="query_processing",
                )
            box_threshold = (
                float(box_threshold_override)
                if box_threshold_override is not None
                else float(self.config.detection.box_threshold)
            )
            category_override = self.config.detection.category_box_thresholds.get(canonical)
            if box_threshold_override is None and category_override is not None:
                box_threshold = float(category_override)
            text_threshold = (
                float(text_threshold_override)
                if text_threshold_override is not None
                else float(self.config.detection.text_threshold)
            )
            is_region = canonical == "marked_region"
            query_obj = ProcessedQuery(
                original=original,
                normalized=normalized,
                canonical_category=canonical,
                formatted_phrase=formatted,
                token_count=0,
                batch_index=-1,
                requested_color=requested_color,
                box_threshold=box_threshold,
                text_threshold=text_threshold,
                is_classical_region=is_region,
            )
            processed.append(query_obj)
        if not processed:
            raise PerceptionError(
                "INVALID_QUERY",
                "no usable queries remain after deduplication",
                stage="query_processing",
            )
        detector_eligible = [
            query
            for query in processed
            if not (self.config.region.enabled and query.is_classical_region)
        ]
        batches: list[QueryBatch] = []
        used_originals: set[str] = set()
        if mode_norm == MODE_INVENTORY and self.config.query.inventory_prompt_batches:
            by_normalized = {q.normalized.lower(): q for q in detector_eligible}
            batch_start = 0
            for group in self.config.query.inventory_prompt_batches:
                group_queries = []
                for phrase in group:
                    query = by_normalized.get(phrase.strip().lower())
                    if query is not None and query.original not in used_originals:
                        group_queries.append(query)
                        used_originals.add(query.original)
                if group_queries:
                    group_batches = self._build_batches(
                        group_queries, start_batch_index=batch_start
                    )
                    batches.extend(group_batches)
                    batch_start = len(batches)
        remaining = [q for q in detector_eligible if q.original not in used_originals]
        if remaining:
            batches.extend(self._build_batches(remaining, start_batch_index=len(batches)))
        # Preserve all processed queries in deterministic requested order while
        # assigning batch indices from the actual detector prompt batches.
        batch_lookup = {
            (q.original, q.formatted_phrase): (batch.batch_index, q.token_count)
            for batch in batches
            for q in batch.queries
        }
        final_processed: list[ProcessedQuery] = []
        for query in processed:
            phrase_tokens = self._token_count(query.formatted_phrase)
            batch_idx, token_count = batch_lookup.get(
                (query.original, query.formatted_phrase),
                (-1, phrase_tokens),
            )
            final_processed.append(
                ProcessedQuery(
                    original=query.original,
                    normalized=query.normalized,
                    canonical_category=query.canonical_category,
                    formatted_phrase=query.formatted_phrase,
                    token_count=int(token_count),
                    batch_index=int(batch_idx),
                    requested_color=query.requested_color,
                    box_threshold=query.box_threshold,
                    text_threshold=query.text_threshold,
                    is_classical_region=query.is_classical_region,
                )
            )
        return QueryPlan(
            requested_queries=requested,
            processed_queries=tuple(final_processed),
            batches=tuple(batches),
            duplicate_queries_removed=tuple(duplicates),
        )

    def format_prompt(self, phrases: list[str]) -> str:
        cleaned = [
            p.strip().rstrip(self.config.query.trailing_punctuation) for p in phrases if p.strip()
        ]
        if not cleaned:
            raise PerceptionError(
                "INVALID_QUERY", "cannot format an empty query prompt", stage="query_processing"
            )
        return self.config.query.separator.join(cleaned) + self.config.query.trailing_punctuation

    def _build_batches(
        self,
        processed: list[ProcessedQuery],
        *,
        start_batch_index: int = 0,
    ) -> list[QueryBatch]:
        max_tokens = int(self.config.query.max_prompt_tokens)
        max_queries = int(self.config.detection.max_queries_per_batch)
        batches: list[QueryBatch] = []
        current: list[ProcessedQuery] = []
        current_prompt = ""
        current_tokens = 0
        batch_index = int(start_batch_index)

        def flush() -> None:
            nonlocal current, current_prompt, current_tokens, batch_index
            if not current:
                return
            batch_queries = []
            for q in current:
                phrase_tokens = self._token_count(q.formatted_phrase)
                batch_queries.append(
                    ProcessedQuery(
                        original=q.original,
                        normalized=q.normalized,
                        canonical_category=q.canonical_category,
                        formatted_phrase=q.formatted_phrase,
                        token_count=phrase_tokens,
                        batch_index=batch_index,
                        requested_color=q.requested_color,
                        box_threshold=q.box_threshold,
                        text_threshold=q.text_threshold,
                        is_classical_region=q.is_classical_region,
                    )
                )
            batches.append(
                QueryBatch(
                    batch_index=batch_index,
                    queries=tuple(batch_queries),
                    prompt=current_prompt,
                    token_count=current_tokens,
                )
            )
            batch_index += 1
            current = []
            current_prompt = ""
            current_tokens = 0

        for query in processed:
            candidate_phrases = [q.formatted_phrase for q in current] + [query.formatted_phrase]
            candidate_prompt = self.format_prompt(candidate_phrases)
            candidate_tokens = self._token_count(candidate_prompt)
            if candidate_tokens > max_tokens or len(current) >= max_queries:
                if not current:
                    raise PerceptionError(
                        "QUERY_TOO_LONG",
                        f"query {query.original!r} requires {candidate_tokens} tokens which exceeds "
                        f"prompt limit {max_tokens}; queries are never silently truncated",
                        stage="query_processing",
                        details={"query": query.original, "token_count": candidate_tokens},
                    )
                flush()
                candidate_prompt = self.format_prompt([query.formatted_phrase])
                candidate_tokens = self._token_count(candidate_prompt)
                if candidate_tokens > max_tokens:
                    raise PerceptionError(
                        "QUERY_TOO_LONG",
                        f"query {query.original!r} requires {candidate_tokens} tokens which exceeds "
                        f"prompt limit {max_tokens}; queries are never silently truncated",
                        stage="query_processing",
                        details={"query": query.original, "token_count": candidate_tokens},
                    )
            current.append(query)
            current_prompt = candidate_prompt
            current_tokens = candidate_tokens
        flush()
        return batches

    # ------------------------------------------------------------ mapping
    @staticmethod
    def normalize_model_label(text: str) -> str:
        normalized = str(text).strip().lower()
        normalized = normalized.replace("-", " - ")
        normalized = re.sub(r"\s+", " ", normalized)
        normalized = re.sub(r"\s*-\s*", " - ", normalized)
        return normalized.strip().rstrip(" .;,")

    def match_prediction_to_query(
        self,
        model_label: str,
        batch_queries: tuple[ProcessedQuery, ...],
    ) -> tuple[ProcessedQuery, bool]:
        """Associate a model text label with one query phrase in its batch."""

        normalized = self.normalize_model_label(model_label)
        for query in batch_queries:
            if normalized == self.normalize_model_label(query.formatted_phrase):
                return query, True
        normalized_compact = normalized.replace(" - ", "-")
        for query in batch_queries:
            if normalized_compact == self.normalize_model_label(query.formatted_phrase).replace(
                " - ", "-"
            ):
                return query, True
        # Prefer the longest phrase contained in the model label or vice versa.
        best: tuple[int, int, ProcessedQuery] | None = None
        for index, query in enumerate(batch_queries):
            candidate = self.normalize_model_label(query.formatted_phrase)
            if not candidate:
                continue
            if candidate in normalized or normalized in candidate:
                score = len(candidate.split())
                if best is None or score > best[0]:
                    best = (score, index, query)
        if best is not None:
            return best[2], False
        # Fall back to token overlap then canonical category.
        label_tokens = set(normalized.replace("-", " ").split())
        for query in batch_queries:
            canonical, _, _ = self.config.categories.canonical_for_text(normalized)
            if canonical not in ("unknown",) and canonical == query.canonical_category:
                return query, False
        if best is None:
            for query in batch_queries:
                q_tokens = set(query.formatted_phrase.replace("-", " ").split())
                if label_tokens & q_tokens:
                    return query, False
        # Deterministic final fallback: first query in the batch flagged as a
        # non-exact association so callers can inspect the mismatch.
        return batch_queries[0], False
