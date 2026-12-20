#!/usr/bin/env python3
"""Export the deterministic skill catalog from implemented skill classes."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for relative in (
    "src/embodied_skills",
    "src/embodied_sim",
    "src/embodied_motion",
    "src/embodied_scene",
):
    path = str(REPO_ROOT / relative)
    if path not in sys.path:
        sys.path.insert(0, path)

from embodied_skills.configuration import load_skills_config  # noqa: E402
from embodied_skills.registry import catalog_yaml  # noqa: E402


def render_catalog(config_dir: Path | str | None = None) -> str:
    config = load_skills_config(config_dir)
    return catalog_yaml(config)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default=str(REPO_ROOT / "config/skill_catalog.yaml"),
        help="catalog output path",
    )
    parser.add_argument("--config-dir", default="")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    output = Path(args.output)
    if not output.is_absolute():
        output = REPO_ROOT / output
    text = render_catalog(args.config_dir or None)
    if args.check:
        if not output.is_file():
            print(f"missing catalog: {output}", file=sys.stderr)
            return 1
        current = output.read_text(encoding="utf-8")
        if current != text:
            print(f"catalog differs from generated implementation: {output}", file=sys.stderr)
            return 1
        print(f"skill catalog up to date: {output}")
        return 0
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")
    print(f"wrote skill catalog: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
