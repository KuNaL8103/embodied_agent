#!/usr/bin/env bash
# Tiered test runner for embodied_agent.
# GPU-intensive or prolonged tests remain opt-in; no GPU tests are implemented in the current baseline.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TIER="unit"
INCLUDE_GPU=0

usage() {
  cat <<'EOF'
Usage: scripts/run_tests.sh [--tier unit|architecture|integration|sim|models|all] [--include-gpu]

Tiers:
  unit          Fast CPU pytest unit tests (includes architecture markers).
  architecture  Static privileged-boundary architecture tests only.
  integration   colcon test, test-result report, and ROS 2 integration pytest tests
                (builds the workspace first if install/setup.bash is missing).
  sim           Headless simulation/geometry smoke tests 02, 03, 04, 06
                (requires scripts/fetch_assets.sh and EGL headless rendering).
  models        Real pretrained-model smoke test 05 and local LLM smoke test 07
                (requires scripts/download_models.sh, Ollama service, and qwen3:1.7b).
  all           unit + integration + sim + models + smoke tests 01, 08, 09.

--include-gpu   Opt-in GPU marker tests only (none implemented in the current baseline; reported NOT RUN).
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --tier)
      [ "$#" -ge 2 ] || { echo "ERROR: --tier requires a value" >&2; exit 2; }
      TIER="$2"
      shift 2
      ;;
    --tier=*)
      TIER="${1#--tier=}"
      shift
      ;;
    --include-gpu)
      INCLUDE_GPU=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [ ! -f "${REPO_ROOT}/.venv/bin/activate" ]; then
  echo "ERROR: project virtual environment missing. Run scripts/setup_env.sh first." >&2
  exit 1
fi

run_unit() {
  echo "=== Tier unit: CPU tests ==="
  pytest -m "unit" "${REPO_ROOT}/tests"
}

run_architecture() {
  echo "=== Tier architecture: privileged boundary checks ==="
  pytest -m "architecture" "${REPO_ROOT}/tests/architecture"
}

run_integration() {
  echo "=== Tier integration: ROS 2 build/test + integration tests ==="
  if [ ! -f "${REPO_ROOT}/install/setup.bash" ]; then
    echo "Workspace install missing; running colcon build..."
    (cd "${REPO_ROOT}" && colcon build)
    # Reload overlay created by the build.
    # shellcheck disable=SC1091
    source "${REPO_ROOT}/scripts/env.sh"
  fi
  (cd "${REPO_ROOT}" && colcon test)
  (cd "${REPO_ROOT}" && colcon test-result --verbose)
  pytest -m "integration" "${REPO_ROOT}/tests"
}

run_smoke() {
  local script="$1"
  echo "=== Running ${script} ==="
  (cd "${REPO_ROOT}" && timeout 600 python3 "scripts/smoke/${script}")
}

run_sim() {
  echo "=== Tier sim: headless simulation/robotics smoke tests ==="
  (cd "${REPO_ROOT}" && ./scripts/fetch_assets.sh)
  run_smoke smoke_02_mujoco_franka.py
  run_smoke smoke_03_mink_ik.py
  run_smoke smoke_04_ompl.py
  run_smoke smoke_06_open3d_rgbd.py
}

run_models() {
  echo "=== Tier models: real foundation-model and local LLM smoke tests ==="
  run_smoke smoke_05_foundation_models.py
  run_smoke smoke_07_ollama_llm.py
}

# shellcheck disable=SC1091
source "${REPO_ROOT}/scripts/env.sh"

if [ "${INCLUDE_GPU}" -eq 1 ]; then
  echo "=== Opt-in GPU marker tests ==="
  set +e
  pytest -m "gpu" "${REPO_ROOT}/tests"
  gpu_status=$?
  set -e
  if [ "${gpu_status}" -eq 5 ]; then
    echo "NOT RUN: no GPU tests are implemented in the current baseline (CPU-only foundation validated)."
  elif [ "${gpu_status}" -ne 0 ]; then
    exit "${gpu_status}"
  fi
fi

case "${TIER}" in
  unit) run_unit ;;
  architecture) run_architecture ;;
  integration) run_integration ;;
  sim) run_sim ;;
  models) run_models ;;
  all)
    run_unit
    run_architecture
    run_integration
    run_sim
    run_models
    run_smoke smoke_01_ros_integration.py
    run_smoke smoke_08_py_trees.py
    run_smoke smoke_09_time_parameterization.py
    ;;
  *)
    echo "ERROR: unknown tier '${TIER}'" >&2
    usage >&2
    exit 2
    ;;
esac

echo "Test tier '${TIER}' completed successfully."
