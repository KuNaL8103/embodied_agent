#!/usr/bin/env bash
# Download pinned Hugging Face foundation-model snapshots into an ignored cache.
# Weights are never committed to git. Requires the project virtual environment.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${REPO_ROOT}/.venv/bin/python"
MODEL_ROOT="${EMBODIED_MODEL_DIR:-${REPO_ROOT}/models}"
HF_HOME_DIR="${HF_HOME:-${MODEL_ROOT}/huggingface}"

if [ ! -x "${PYTHON}" ]; then
  echo "ERROR: project virtual environment missing. Run scripts/setup_env.sh first." >&2
  exit 1
fi

mkdir -p "${HF_HOME_DIR}"

export HF_HOME="${HF_HOME_DIR}"
export PYTHONNOUSERSITE=1

"${PYTHON}" - "${HF_HOME_DIR}" <<'PY'
import json
import os
import sys
import time
from pathlib import Path

from huggingface_hub import snapshot_download

local_root = Path(sys.argv[1])

MODELS = [
    {
        "name": "grounding-dino-tiny",
        "repo_id": "IDEA-Research/grounding-dino-tiny",
        "revision": "a2bb814dd30d776dcf7e30523b00659f4f141c71",
        # Safetensors + tokenizer/config only; skip the duplicate pytorch_model.bin.
        "allow_patterns": [
            "*.json",
            "*.txt",
            "model.safetensors",
        ],
    },
    {
        "name": "sam2.1-hiera-tiny",
        "repo_id": "facebook/sam2.1-hiera-tiny",
        "revision": "de431c4043854a71d8101e17995dfe596bf101a5",
        "allow_patterns": [
            "*.json",
            "*.yaml",
            "model.safetensors",
        ],
    },
]

manifest = {"models": []}
for spec in MODELS:
    target = local_root / spec["name"]
    print(f"Downloading {spec['repo_id']} @ {spec['revision']} -> {target}")
    t0 = time.perf_counter()
    path = snapshot_download(
        repo_id=spec["repo_id"],
        revision=spec["revision"],
        local_dir=str(target),
        allow_patterns=spec["allow_patterns"],
    )
    elapsed = time.perf_counter() - t0
    total_bytes = sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file())
    manifest["models"].append(
        {
            "name": spec["name"],
            "repo_id": spec["repo_id"],
            "revision": spec["revision"],
            "local_dir": str(Path(path).relative_to(local_root)),
            "size_bytes": total_bytes,
            "download_seconds": round(elapsed, 3),
        }
    )
    print(f"  done in {elapsed:.1f}s, {total_bytes / 1e6:.1f} MB")

manifest_path = local_root / "manifest.json"
manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
print(f"Wrote {manifest_path}")
PY
