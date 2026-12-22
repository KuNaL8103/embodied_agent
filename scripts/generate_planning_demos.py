#!/usr/bin/env python3
"""Render genuine frozen-evaluation planning figures from saved evidence.

Reads the summary JSON files produced by
``scripts/validation/planning_validation.py summarize`` under the gitignored
``artifacts/task_planning/runs`` directory and renders a compact comparison
figure. It does not re-run inference or alter metrics.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _slug(tag: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in tag)


def _load_summary(runs_dir: Path, model: str, split: str) -> dict[str, Any]:
    path = runs_dir / _slug(model) / split / "summary.json"
    if not path.is_file():
        raise FileNotFoundError(f"summary missing for {model}: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _family_rates(summary: dict[str, Any]) -> dict[str, float]:
    totals: Counter[str] = Counter()
    correct: Counter[str] = Counter()
    for case in summary.get("per_case", []):
        family = str(case.get("family", ""))
        totals[family] += 1
        if case.get("outcome_correct"):
            correct[family] += 1
    return {
        family: (100.0 * correct[family] / totals[family]) if totals[family] else 0.0
        for family in sorted(totals)
    }


def _expected_category_rates(summary: dict[str, Any]) -> dict[str, tuple[int, int]]:
    totals: Counter[str] = Counter()
    correct: Counter[str] = Counter()
    for case in summary.get("per_case", []):
        status = str(case.get("expected_status", ""))
        totals[status] += 1
        if case.get("outcome_correct"):
            correct[status] += 1
    return {status: (correct[status], totals[status]) for status in totals}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        action="append",
        default=None,
        help="Model tag to include (repeatable); defaults to the two frozen-set models.",
    )
    parser.add_argument("--split", default="final")
    parser.add_argument("--artifact-root", default="artifacts/task_planning")
    parser.add_argument("--output", default="docs/media/planning_evaluation.png")
    args = parser.parse_args(argv)
    models = args.model or ["qwen2.5:1.5b-instruct", "qwen3:1.7b"]
    artifact_root = Path(args.artifact_root)
    if not artifact_root.is_absolute():
        artifact_root = ROOT / artifact_root
    runs_dir = artifact_root / "runs"
    summaries = {model: _load_summary(runs_dir, model, args.split) for model in models}

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    colors = ["#2a6f97", "#e09f3e", "#6a4c93", "#2a9d8f"]
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 7.2), constrained_layout=True)

    # Panel 1: model-level rates.
    metric_keys = [
        ("overall_outcome_correct_rate", "Overall outcome\ncorrect"),
        ("feasible_plan_correctness_rate", "Feasible plan\ncorrect"),
        ("first_attempt_semantic_valid_rate", "First-attempt\nsemantic valid"),
        ("semantic_valid_after_repair_rate", "Semantic valid\nafter <=2 repairs"),
    ]
    x = np.arange(len(metric_keys))
    width = 0.36
    for index, model in enumerate(models):
        values = [
            100.0 * float(summaries[model]["metrics"].get(key, 0.0)) for key, _ in metric_keys
        ]
        bars = axes[0].bar(
            x + (index - (len(models) - 1) / 2.0) * width,
            values,
            width,
            label=model,
            color=colors[index % len(colors)],
        )
        for bar, value in zip(bars, values, strict=False):
            axes[0].text(
                bar.get_x() + bar.get_width() / 2.0,
                value + 1.2,
                f"{value:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
    axes[0].set_xticks(x, [label for _, label in metric_keys], fontsize=8)
    axes[0].set_ylim(0, 112)
    axes[0].set_ylabel("Percent")
    axes[0].set_title("Frozen-set model comparison", fontsize=11, weight="bold")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=8, loc="lower right")
    axes[0].axhline(70.0, color="#b23a48", linestyle="--", linewidth=1.0, alpha=0.8)
    axes[0].text(
        len(metric_keys) - 0.52,
        71.5,
        "70% target",
        color="#b23a48",
        fontsize=7.5,
        ha="right",
    )

    # Panel 2: per-family outcome-correct rates.
    family_rates = {model: _family_rates(summaries[model]) for model in models}
    families = sorted(
        {family for rates in family_rates.values() for family in rates},
        key=lambda name: (
            -family_rates[models[0]].get(name, 0.0),
            name,
        ),
    )
    y = np.arange(len(families))
    height = 0.36
    for index, model in enumerate(models):
        values = [family_rates[model].get(family, 0.0) for family in families]
        axes[1].barh(
            y + (index - (len(models) - 1) / 2.0) * height,
            values,
            height,
            label=model,
            color=colors[index % len(colors)],
        )
    axes[1].set_yticks(y, [family.replace("_", " ") for family in families], fontsize=7)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, 105)
    axes[1].set_xlabel("Outcome-correct rate (%)")
    axes[1].set_title("Per-family frozen-set outcomes", fontsize=11, weight="bold")
    axes[1].grid(axis="x", alpha=0.25)
    axes[1].legend(fontsize=7.5, loc="lower right")

    # Panel 3: expected-status categories and latency/summary annotations.
    status_order = ["PLAN", "NEEDS_CLARIFICATION", "PERCEPTION_NEEDED", "INFEASIBLE"]
    status_x = np.arange(len(status_order))
    for index, model in enumerate(models):
        category = _expected_category_rates(summaries[model])
        values = []
        labels = []
        for status in status_order:
            correct, total = category.get(status, (0, 0))
            values.append(100.0 * correct / total if total else 0.0)
            labels.append(f"{correct}/{total}")
        bars = axes[2].bar(
            status_x + (index - (len(models) - 1) / 2.0) * width,
            values,
            width,
            label=model,
            color=colors[index % len(colors)],
        )
        for bar, label in zip(bars, labels, strict=False):
            axes[2].text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 1.2,
                label,
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
    axes[2].set_xticks(
        status_x,
        ["PLAN", "NEEDS\nCLARIFICATION", "PERCEPTION\nNEEDED", "INFEASIBLE"],
        fontsize=8,
    )
    axes[2].set_ylim(0, 112)
    axes[2].set_ylabel("Correct within expected status (%)")
    axes[2].set_title("Outcome categories (fraction correct)", fontsize=11, weight="bold")
    axes[2].grid(axis="y", alpha=0.25)
    axes[2].legend(fontsize=8, loc="lower right")

    first = summaries[models[0]]
    manifest_hash = str(first.get("manifest_hash", ""))[:12]
    note_lines = [
        f"Frozen cases: {first.get('expected_cases', 0)} | families: "
        f"{first.get('metrics', {}).get('family_count', 0)} | manifest: {manifest_hash}",
    ]
    for model in models:
        metrics = summaries[model].get("metrics", {})
        latency = metrics.get("latency_s", {}).get("wall", {})
        resources = summaries[model].get("resources", {})
        note_lines.append(
            f"{model}: {metrics.get('outcome_correct', 0)}/{metrics.get('total_cases', 0)} correct; "
            f"LLM calls {metrics.get('llm_called_cases', 0)}; repairs "
            f"{metrics.get('repair_frequency', 0.0) * 100:.1f}%; wall mean "
            f"{float(latency.get('mean', 0.0) or 0.0):.1f}s; "
            f"peak Ollama RSS {float(resources.get('peak_ollama_rss_mib', 0.0) or 0.0):.0f} MiB"
        )
    fig.suptitle(
        "Local symbolic planning — frozen development evaluation (not full-system benchmarks)",
        fontsize=13,
        weight="bold",
    )
    fig.text(0.01, 0.01, "\n".join(note_lines), fontsize=7.8, va="bottom", family="monospace")

    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    plt.close(fig)
    summary_path = artifact_root / "demos" / "planning_evaluation_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(
            {
                "models": models,
                "split": args.split,
                "manifest_hash": first.get("manifest_hash", ""),
                "metrics": {model: summaries[model].get("metrics", {}) for model in models},
                "figure": str(output.relative_to(ROOT))
                if output.is_relative_to(ROOT)
                else str(output),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"figure": str(output), "models": models}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
