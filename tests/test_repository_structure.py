"""Unit tests for repository structure, benchmark configuration, and hygiene rules."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.unit


REQUIRED_DOCS = [
    "README.md",
    "LICENSE",
    "docs/ATTRIBUTION.md",
    "docs/ARCHITECTURE.md",
    "docs/BENCHMARKS.md",
    "docs/CHANGELOG.md",
    "docs/INTERFACES.md",
    "docs/ROADMAP.md",
    "docs/SETUP.md",
    "docs/TESTING.md",
    "docs/TROUBLESHOOTING.md",
]


@pytest.mark.parametrize("relative_path", REQUIRED_DOCS)
def test_required_documentation_exists_and_nonempty(relative_path):
    path = ROOT / relative_path
    assert path.is_file(), f"missing required documentation file: {relative_path}"
    assert path.stat().st_size > 50, f"documentation file is unexpectedly empty: {relative_path}"


def test_required_directories_and_scripts_exist():
    for relative in [
        "config/profiles",
        "scripts/smoke",
        "docs",
        "benchmarks/families",
        "benchmarks/profiles",
        "tests/architecture",
        "tests/fixtures",
        ".github/workflows/ci.yml",
        "requirements/base.txt",
        "requirements/dev.txt",
        "requirements/torch-cpu.txt",
        "requirements/torch-cu124.txt",
        "scripts/audit_env.sh",
        "scripts/setup_env.sh",
        "scripts/env.sh",
        "scripts/fetch_assets.sh",
        "scripts/download_models.sh",
        "scripts/run_tests.sh",
    ]:
        assert (ROOT / relative).exists(), f"missing required path: {relative}"


def test_gitignore_excludes_generated_and_large_artifacts():
    lines = {
        line.strip()
        for line in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    for pattern in [
        ".venv/",
        "build/",
        "install/",
        "log/",
        "artifacts/",
        "assets/external/",
        "models/",
        "__pycache__/",
        ".pytest_cache/",
        ".ruff_cache/",
        "AGENTS.md",
        "CLAUDE.md",
        ".development/",
    ]:
        assert pattern in lines, f".gitignore missing required pattern: {pattern}"


def test_benchmark_splits_are_disjoint_and_sufficient():
    splits = yaml.safe_load((ROOT / "benchmarks/splits.yaml").read_text(encoding="utf-8"))
    dev = splits["splits"]["development"]["seeds"]
    held_out = splits["splits"]["held_out"]["seeds"]
    assert len(dev) >= 12
    assert len(held_out) >= 100
    assert len(set(dev)) == len(dev), "development seeds contain duplicates"
    assert len(set(held_out)) == len(held_out), "held-out seeds contain duplicates"
    assert set(dev).isdisjoint(set(held_out)), "development and held-out seeds overlap"
    assert "must not be used" in splits["evaluation_policy"]["held_out"].lower()


def test_benchmark_profiles_match_episode_targets():
    smoke = yaml.safe_load((ROOT / "benchmarks/profiles/smoke.yaml").read_text(encoding="utf-8"))
    standard = yaml.safe_load(
        (ROOT / "benchmarks/profiles/standard.yaml").read_text(encoding="utf-8")
    )
    extended = yaml.safe_load(
        (ROOT / "benchmarks/profiles/extended.yaml").read_text(encoding="utf-8")
    )
    assert smoke["episodes"] == 12
    assert standard["episodes"] == 50
    assert extended["episodes"] >= 100
    assert extended["min_instruction_families"] >= 10
    assert smoke["split"] == "development"
    assert standard["split"] == "held_out"
    assert extended["split"] == "held_out"


def test_benchmark_instruction_families_cover_eleven_families():
    families = yaml.safe_load(
        (ROOT / "benchmarks/families/instruction_families.yaml").read_text(encoding="utf-8")
    )
    entries = families["families"]
    assert len(entries) == 11
    assert len({entry["id"] for entry in entries}) == 11
    assert all(entry["examples"] for entry in entries)


def test_documentation_local_links_and_media_are_valid():
    markdown_files = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
    link_pattern = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
    for path in markdown_files:
        text = path.read_text(encoding="utf-8")
        for match in link_pattern.finditer(text):
            target = match.group(1).strip()
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            local = target.split("#", 1)[0].strip("<>")
            if not local:
                continue
            resolved = (path.parent / local).resolve()
            try:
                resolved.relative_to(ROOT.resolve())
            except ValueError:
                pytest.fail(f"{path}: link target escapes repository: {target}")
            assert resolved.exists(), f"{path}: broken local link: {target}"

    media_dir = ROOT / "docs/media"
    prose = (ROOT / "README.md").read_text(encoding="utf-8")
    for path in sorted((ROOT / "docs").glob("*.md")):
        prose += path.read_text(encoding="utf-8")
    prose += (media_dir / "README.md").read_text(encoding="utf-8")
    for asset in sorted(media_dir.iterdir()):
        assert asset.is_file(), asset
        assert asset.stat().st_size <= 3 * 1024 * 1024, f"media asset exceeds 3 MiB: {asset.name}"
        if asset.name != "README.md":
            assert asset.name in prose, f"unreferenced media asset: {asset.name}"


def test_manifest_history_is_portable_and_has_no_absolute_home_paths():
    history = ROOT / "benchmarks/manifests/manifest_history.jsonl"
    entries = [
        json.loads(line) for line in history.read_text(encoding="utf-8").splitlines() if line
    ]
    assert entries
    for entry in entries:
        archived_at = entry["archived_at"]
        assert not Path(archived_at).is_absolute(), archived_at
        assert archived_at.startswith("benchmarks/manifests/archive/"), archived_at
        assert (ROOT / archived_at).is_file(), archived_at
