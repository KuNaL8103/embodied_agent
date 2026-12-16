#!/usr/bin/env python3
"""Aggregate dependency smoke-test result artifacts into JSON and Markdown summaries."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from smoke_common import aggregate_results, markdown_table  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task-dir",
        default="artifacts/task_1",
        help="Directory containing per-smoke-test result.json files.",
    )
    parser.add_argument("--json-out", default=None, help="Path for aggregate JSON output.")
    parser.add_argument("--md-out", default=None, help="Path for aggregate Markdown output.")
    args = parser.parse_args()

    task_dir = Path(args.task_dir)
    summary = aggregate_results(task_dir)
    table = markdown_table(summary)
    print(table, end="")

    json_out = Path(args.json_out) if args.json_out else task_dir / "smoke_summary.json"
    md_out = Path(args.md_out) if args.md_out else task_dir / "smoke_summary.md"
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    md_out.write_text(table, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
