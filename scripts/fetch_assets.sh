#!/usr/bin/env bash
# Fetch pinned external simulation assets for embodied_agent.
# Only the Franka Emika Panda model from MuJoCo Menagerie is required for the current foundation.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MENAGERIE_URL="https://github.com/google-deepmind/mujoco_menagerie.git"
MENAGERIE_COMMIT="c78175e250ba36b0c131b8886bdce64eb77bb22a"
EXTERNAL_DIR="${REPO_ROOT}/assets/external"
DEST="${EXTERNAL_DIR}/mujoco_menagerie"
MANIFEST="${EXTERNAL_DIR}/manifest.json"

mkdir -p "${EXTERNAL_DIR}"

if ! command -v git >/dev/null 2>&1; then
  echo "ERROR: git is required to fetch MuJoCo Menagerie assets." >&2
  exit 1
fi

need_fetch=1
if [ -d "${DEST}/.git" ] && [ -f "${DEST}/franka_emika_panda/panda.xml" ]; then
  current_commit="$(git -C "${DEST}" rev-parse HEAD 2>/dev/null || true)"
  if [ "${current_commit}" = "${MENAGERIE_COMMIT}" ]; then
    need_fetch=0
  fi
fi

if [ "${need_fetch}" -eq 1 ]; then
  echo "Fetching MuJoCo Menagerie at pinned commit ${MENAGERIE_COMMIT}..."
  rm -rf "${DEST}"
  mkdir -p "${DEST}"
  git -C "${DEST}" init -q
  git -C "${DEST}" remote add origin "${MENAGERIE_URL}"
  git -C "${DEST}" sparse-checkout init --cone
  git -C "${DEST}" sparse-checkout set franka_emika_panda
  if ! GIT_TERMINAL_PROMPT=0 git -C "${DEST}" fetch --depth 1 --filter=blob:none origin "${MENAGERIE_COMMIT}"; then
    echo "ERROR: failed to fetch MuJoCo Menagerie commit ${MENAGERIE_COMMIT}." >&2
    echo "Check network access to ${MENAGERIE_URL} and retry scripts/fetch_assets.sh." >&2
    exit 1
  fi
  git -C "${DEST}" checkout -q FETCH_HEAD
else
  echo "MuJoCo Menagerie already present at pinned commit ${MENAGERIE_COMMIT}."
fi

if [ ! -f "${DEST}/franka_emika_panda/panda.xml" ]; then
  echo "ERROR: Franka Panda model missing from ${DEST}/franka_emika_panda." >&2
  exit 1
fi
if [ ! -f "${DEST}/franka_emika_panda/LICENSE" ]; then
  echo "ERROR: expected Franka Panda license file is missing." >&2
  exit 1
fi
if [ ! -f "${DEST}/LICENSE" ]; then
  echo "ERROR: expected MuJoCo Menagerie license file is missing." >&2
  exit 1
fi

verified_commit="$(git -C "${DEST}" rev-parse HEAD)"
cat > "${MANIFEST}" <<EOF
{
  "source": "${MENAGERIE_URL}",
  "pinned_commit": "${MENAGERIE_COMMIT}",
  "verified_head": "${verified_commit}",
  "sparse_paths": ["franka_emika_panda"],
  "root_license": "mujoco_menagerie/LICENSE",
  "model_license": "mujoco_menagerie/franka_emika_panda/LICENSE"
}
EOF

echo "Verified MuJoCo Menagerie commit: ${verified_commit}"
echo "Franka Panda model: ${DEST}/franka_emika_panda/panda.xml"
echo "Manifest: ${MANIFEST}"
