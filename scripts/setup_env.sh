#!/usr/bin/env bash
# Create the isolated project virtual environment and install pinned Python dependencies.
# Never installs Python packages globally and never requires sudo.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${REPO_ROOT}/.venv"
TORCH_VARIANT="${EMBODIED_TORCH_VARIANT:-cpu}"
INSTALL_DEV=1
RECREATE=0

usage() {
  cat <<'EOF'
Usage: scripts/setup_env.sh [options]

Options:
  --torch cpu|cu124   Select CPU or CUDA 12.4 PyTorch wheels (default: cpu)
  --no-dev            Skip development tools (pytest, ruff)
  --recreate          Remove and recreate .venv first
  -h, --help          Show this help

Environment:
  EMBODIED_TORCH_VARIANT  Alternative way to select cpu|cu124 (default: cpu)
  EMBODIED_SKIP_PIP_BOOTSTRAP=1  Do not download get-pip.py if pip is missing

The script is idempotent: existing verified packages are not reinstalled.
Model weights and external simulation assets are handled by download_models.sh
and fetch_assets.sh, not by this script.
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --torch)
      if [ "$#" -lt 2 ]; then
        echo "ERROR: --torch requires an argument (cpu or cu124)" >&2
        exit 2
      fi
      TORCH_VARIANT="$2"
      shift 2
      ;;
    --torch=*)
      TORCH_VARIANT="${1#--torch=}"
      shift
      ;;
    --no-dev)
      INSTALL_DEV=0
      shift
      ;;
    --recreate)
      RECREATE=1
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

case "${TORCH_VARIANT}" in
  cpu) TORCH_REQUIREMENTS="${REPO_ROOT}/requirements/torch-cpu.txt" ;;
  cu124) TORCH_REQUIREMENTS="${REPO_ROOT}/requirements/torch-cu124.txt" ;;
  *)
    echo "ERROR: unsupported PyTorch variant '${TORCH_VARIANT}'. Use 'cpu' or 'cu124'." >&2
    exit 2
    ;;
esac

if [ "${TORCH_VARIANT}" = "cu124" ] && ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "WARNING: nvidia-smi not found; CUDA PyTorch wheels will install but GPU acceleration will be unavailable." >&2
fi

# ------------------------------------------------------------------ system prerequisites
missing=0
require_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "ERROR: required command '$1' not found. $2" >&2
    missing=1
  fi
}
require_cmd git "Install git (sudo apt-get install git)."
require_cmd cmake "Install cmake (sudo apt-get install cmake)."
require_cmd g++ "Install a C++ compiler (sudo apt-get install build-essential)."
require_cmd curl "Install curl (sudo apt-get install curl)."

if [ ! -x /usr/bin/python3 ]; then
  echo "ERROR: /usr/bin/python3 not found." >&2
  missing=1
else
  if ! /usr/bin/python3 -c 'import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 12) else 1)'; then
    echo "ERROR: Python 3.12 is required (found $(/usr/bin/python3 --version 2>&1))." >&2
    missing=1
  fi
fi

if [ ! -f /opt/ros/jazzy/setup.bash ]; then
  echo "ERROR: ROS 2 Jazzy not found at /opt/ros/jazzy/setup.bash." >&2
  echo "Install ROS 2 Jazzy on Ubuntu 24.04 before running setup_env.sh." >&2
  missing=1
fi
for tool in colcon rosdep; do
  if ! command -v "${tool}" >/dev/null 2>&1; then
    echo "ERROR: '${tool}' not found on PATH (ROS 2 Jazzy dev tools are required)." >&2
    missing=1
  fi
done
if [ "${missing}" -ne 0 ]; then
  echo "ERROR: system prerequisites are incomplete; resolve the messages above and retry." >&2
  exit 1
fi

# ------------------------------------------------------------------ virtual environment
if [ "${RECREATE}" -eq 1 ]; then
  echo "Recreating virtual environment at ${VENV_DIR}..."
  rm -rf "${VENV_DIR}"
fi

if [ ! -x "${VENV_DIR}/bin/python" ]; then
  echo "Creating virtual environment at ${VENV_DIR} (with system site-packages)..."
  rm -rf "${VENV_DIR}"
  if ! /usr/bin/python3 -m venv --system-site-packages "${VENV_DIR}" >/tmp/embodied_venv_create.log 2>&1; then
    echo "Standard venv creation failed (ensurepip may be unavailable); retrying with --without-pip."
    rm -rf "${VENV_DIR}"
    if ! /usr/bin/python3 -m venv --system-site-packages --without-pip "${VENV_DIR}"; then
      echo "ERROR: failed to create virtual environment at ${VENV_DIR}." >&2
      exit 1
    fi
  fi
fi

if ! grep -q '^include-system-site-packages = true' "${VENV_DIR}/pyvenv.cfg" 2>/dev/null; then
  echo "ERROR: ${VENV_DIR} must be created with --system-site-packages so ROS 2 packages are visible." >&2
  exit 1
fi

VENV_PY="${VENV_DIR}/bin/python"
export PYTHONNOUSERSITE=1

if ! "${VENV_PY}" -m pip --version >/dev/null 2>&1; then
  if [ "${EMBODIED_SKIP_PIP_BOOTSTRAP:-0}" = "1" ]; then
    echo "ERROR: pip is missing from ${VENV_DIR} and EMBODIED_SKIP_PIP_BOOTSTRAP=1." >&2
    exit 1
  fi
  echo "Bootstrapping pip inside ${VENV_DIR} using the official get-pip.py script..."
  _get_pip="$(mktemp /tmp/embodied_get-pip.XXXXXX.py)"
  trap 'rm -f "${_get_pip:-}"' EXIT
  if ! curl -fsSL --retry 3 --max-time 120 https://bootstrap.pypa.io/get-pip.py -o "${_get_pip}"; then
    echo "ERROR: failed to download get-pip.py. Check network access or install python3.12-venv." >&2
    exit 1
  fi
  if ! "${VENV_PY}" "${_get_pip}" --no-cache-dir; then
    echo "ERROR: get-pip.py failed inside ${VENV_DIR}." >&2
    exit 1
  fi
  rm -f "${_get_pip}"
  trap - EXIT
fi

echo "Using venv Python: $("${VENV_PY}" --version) (${VENV_PY})"
"${VENV_PY}" -m pip --version

# ------------------------------------------------------------------ Python dependencies
CONSTRAINTS="${REPO_ROOT}/requirements/constraints.txt"
echo "Installing pinned runtime dependencies (base + ${TORCH_VARIANT} PyTorch)..."
"${VENV_PY}" -m pip install --no-cache-dir -c "${CONSTRAINTS}" -r "${REPO_ROOT}/requirements/base.txt"
"${VENV_PY}" -m pip install --no-cache-dir -c "${CONSTRAINTS}" -r "${TORCH_REQUIREMENTS}"
if [ "${INSTALL_DEV}" -eq 1 ]; then
  echo "Installing pinned development tools..."
  "${VENV_PY}" -m pip install --no-cache-dir -c "${CONSTRAINTS}" -r "${REPO_ROOT}/requirements/dev.txt"
fi

# ------------------------------------------------------------------ verification
echo "Verifying key imports from the project environment..."
"${VENV_PY}" - <<'PY'
import importlib

checks = [
    "numpy",
    "scipy",
    "yaml",
    "mujoco",
    "mink",
    "ompl",
    "toppra",
    "pydantic",
    "py_trees",
    "open3d",
    "torch",
    "transformers",
    "cv2",
    "pytest",
]
failed = []
from importlib import metadata

distribution_names = {
    "yaml": "PyYAML",
    "py_trees": "py-trees",
    "cv2": "opencv-python-headless",
}
for name in checks:
    try:
        module = importlib.import_module(name)
        version = getattr(module, "__version__", None)
        if not version:
            try:
                version = metadata.version(distribution_names.get(name, name))
            except metadata.PackageNotFoundError:
                version = "version-metadata-unavailable"
        print(f"  OK {name}: {version}")
    except Exception as exc:  # noqa: BLE001 - report all import failures
        failed.append((name, f"{type(exc).__name__}: {exc}"))
if failed:
    for name, error in failed:
        print(f"  FAIL {name}: {error}")
    raise SystemExit(1)
PY

cat <<EOF
Environment setup complete.

Next steps:
  source scripts/env.sh
  ./scripts/fetch_assets.sh       # pinned MuJoCo Menagerie Franka Panda model
  ./scripts/download_models.sh    # pinned Grounding DINO + SAM 2.1 snapshots
  colcon build
EOF
