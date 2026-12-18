"""Unit tests for query normalization, canonicalization, formatting, and batching."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from embodied_perception.configuration import load_perception_config
from embodied_perception.query_processor import QueryProcessor
from embodied_perception.types import PerceptionError

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "config"

pytestmark = pytest.mark.unit


class CountingTokenizer:
    """Deterministic tokenizer stub: one token per whitespace word plus specials."""

    def __call__(self, text, **kwargs):
        tokens = str(text).split()
        return {"input_ids": [0, *range(len(tokens)), 1]}


def test_configuration_loads_with_inventory_batches_and_pins():
    config = load_perception_config(CONFIG_DIR)
    assert config.detection.model_id == "IDEA-Research/grounding-dino-tiny"
    assert config.detection.revision == "a2bb814dd30d776dcf7e30523b00659f4f141c71"
    assert config.segmentation.model_id == "facebook/sam2.1-hiera-tiny"
    assert config.segmentation.revision == "de431c4043854a71d8101e17995dfe596bf101a5"
    assert config.query.max_prompt_tokens <= 256
    covered = {
        phrase.lower() for group in config.query.inventory_prompt_batches for phrase in group
    }
    assert covered == {phrase.lower() for phrase in config.inventory_vocabulary}
    assert "marked region" in covered and "cylinder" in covered


def test_inventory_batches_group_competing_terms_and_skip_regions_for_detector():
    config = load_perception_config(CONFIG_DIR)
    processor = QueryProcessor(config, tokenizer=CountingTokenizer())
    plan = processor.process(mode="INVENTORY", queries=[])
    assert len(plan.processed_queries) == len(config.inventory_vocabulary)
    assert len(plan.batches) == 2
    prompts = [batch.prompt for batch in plan.batches]
    assert any("cylinder." == prompt for prompt in prompts)
    assert all("marked region" not in prompt for prompt in prompts)
    region_queries = [q for q in plan.processed_queries if q.is_classical_region]
    assert len(region_queries) == 1
    assert region_queries[0].batch_index == -1
    for query in plan.processed_queries:
        assert query.token_count >= 1


def test_targeted_queries_canonicalize_synonyms_colors_and_preserve_mapping():
    config = load_perception_config(CONFIG_DIR)
    processor = QueryProcessor(config, tokenizer=CountingTokenizer())
    queries = [
        "  red   cube ",
        "red cube",
        "yellow cylinder",
        "small green rectangular block",
        "orange fruit",
        "purple box",
        "mug",
        "banana-like object",
        "target region",
        "quantum flux capacitor",
    ]
    plan = processor.process(mode="TARGETED", queries=queries)
    by_original = {q.original: q for q in plan.processed_queries}
    assert plan.duplicate_queries_removed == ("red cube",)
    assert by_original["  red   cube "].canonical_category == "cube"
    assert by_original["  red   cube "].requested_color == "red"
    assert by_original["  red   cube "].formatted_phrase == "red cube"
    assert by_original["yellow cylinder"].canonical_category == "cylinder"
    assert by_original["yellow cylinder"].requested_color == "yellow"
    assert by_original["small green rectangular block"].canonical_category == "rectangular_block"
    assert by_original["small green rectangular block"].requested_color == "green"
    assert by_original["orange fruit"].canonical_category == "orange"
    assert by_original["orange fruit"].requested_color is None
    assert by_original["purple box"].canonical_category == "container"
    assert by_original["purple box"].requested_color == "purple"
    assert by_original["mug"].canonical_category == "cup"
    assert by_original["banana-like object"].canonical_category == "elongated_fruit"
    assert by_original["target region"].canonical_category == "marked_region"
    assert by_original["quantum flux capacitor"].canonical_category == "unknown"
    assert "red cube. yellow cylinder. small green rectangular block." in plan.batches[0].prompt
    assert plan.batches[0].prompt.endswith(".")


@pytest.mark.parametrize("queries", [[], ["", "   "]])
def test_empty_queries_rejected(queries):
    config = load_perception_config(CONFIG_DIR)
    processor = QueryProcessor(config, tokenizer=CountingTokenizer())
    with pytest.raises(PerceptionError) as exc:
        processor.process(mode="TARGETED", queries=queries)
    assert exc.value.code == "INVALID_QUERY"


def test_invalid_mode_and_too_many_queries_rejected():
    config = load_perception_config(CONFIG_DIR)
    processor = QueryProcessor(config, tokenizer=CountingTokenizer())
    with pytest.raises(PerceptionError) as exc:
        processor.process(mode="SOMETHING", queries=["cube"])
    assert exc.value.code == "INVALID_MODE"
    too_many = [f"object {i}" for i in range(config.query.max_queries_per_request + 1)]
    with pytest.raises(PerceptionError) as exc:
        processor.process(mode="TARGETED", queries=too_many)
    assert exc.value.code == "INVALID_QUERY"


def test_token_limit_batches_and_rejects_without_truncation():
    config = load_perception_config(CONFIG_DIR)
    tight_query = dataclasses.replace(config.query, max_prompt_tokens=8)
    config = dataclasses.replace(config, query=tight_query)
    processor = QueryProcessor(config, tokenizer=CountingTokenizer())
    plan = processor.process(
        mode="TARGETED",
        queries=["red cube", "blue cylinder", "green block", "yellow tray"],
    )
    assert len(plan.batches) >= 2
    for batch in plan.batches:
        assert batch.token_count <= 8
        assert all(q.batch_index == batch.batch_index for q in batch.queries)
    long_query = " ".join(["word"] * 20)
    with pytest.raises(PerceptionError) as exc:
        processor.process(mode="TARGETED", queries=[long_query])
    assert exc.value.code == "QUERY_TOO_LONG"


def test_prediction_mapping_handles_hyphen_and_multi_phrase_labels():
    config = load_perception_config(CONFIG_DIR)
    processor = QueryProcessor(config, tokenizer=CountingTokenizer())
    plan = processor.process(
        mode="TARGETED",
        queries=["banana-like object", "rectangular block", "cube"],
    )
    queries = plan.batches[0].queries
    by_original = {q.original: q for q in queries}
    mapped, exact = processor.match_prediction_to_query("banana - like object", queries)
    assert mapped.original == "banana-like object"
    assert exact is True
    mapped, exact = processor.match_prediction_to_query("cube rectangular block", queries)
    assert mapped.original == "rectangular block"
    assert exact is False
    mapped, _ = processor.match_prediction_to_query("unrelated phrase", queries)
    assert mapped.original in {q.original for q in queries}
    del by_original


def test_query_processor_does_not_depend_on_simulator_modules():
    import embodied_perception.query_processor as module

    source = Path(module.__file__).read_text(encoding="utf-8")
    assert "embodied_sim" not in source
    assert "scenario" not in source.lower()
