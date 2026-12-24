#!/usr/bin/env bash
# Source this file to configure the embodied_agent ROS 2 Jazzy + Python environment:
#   source scripts/env.sh
# It sources ROS 2 Jazzy, activates .venv, sources the workspace overlay if
# present, excludes user-site packages, and selects localhost ROS discovery.
# This file is not meant to be executed directly.

if [ "${BASH_SOURCE[0]}" = "${0}" ]; then
  echo "ERROR: source this script instead of executing it: source scripts/env.sh" >&2
  exit 1
fi

_embodied_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [ ! -f /opt/ros/jazzy/setup.bash ]; then
  echo "ERROR: ROS 2 Jazzy not found at /opt/ros/jazzy/setup.bash" >&2
  return 1
fi
if [ ! -f "${_embodied_root}/.venv/bin/activate" ]; then
  echo "ERROR: project virtual environment missing. Run scripts/setup_env.sh first." >&2
  return 1
fi

_embodied_had_nounset=0
case $- in
  *u*) _embodied_had_nounset=1 ;;
esac
set +u

# shellcheck disable=SC1091
source /opt/ros/jazzy/setup.bash
# shellcheck disable=SC1091
source "${_embodied_root}/.venv/bin/activate"
if [ -f "${_embodied_root}/install/setup.bash" ]; then
  # shellcheck disable=SC1091
  source "${_embodied_root}/install/setup.bash"
fi

# colcon/ament_python generate console-script shebangs with the system Python
# (#!/usr/bin/python3), so activating .venv alone is NOT sufficient for
# `ros2 run`. Expose only the project venv site-packages through PYTHONPATH so
# those nodes can import project dependencies while NumPy remains the system
# apt 1.26.4 build (no NumPy ABI conflict).
_embodied_venv_site="$("${_embodied_root}/.venv/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
if [ -z "${_embodied_venv_site}" ] || [ ! -d "${_embodied_venv_site}" ]; then
  echo "ERROR: could not resolve project virtual environment site-packages." >&2
  if [ "${_embodied_had_nounset}" -eq 1 ]; then
    set -u
  fi
  unset _embodied_root _embodied_had_nounset _embodied_venv_site
  return 1
fi
case ":${PYTHONPATH:-}:" in
  *":${_embodied_venv_site}:"*) ;;
  *) export PYTHONPATH="${_embodied_venv_site}${PYTHONPATH:+:${PYTHONPATH}}" ;;
esac

if [ "${_embodied_had_nounset}" -eq 1 ]; then
  set -u
fi

export EMBODIED_AGENT_ROOT="${_embodied_root}"
# Hide user-site (~/.local) packages so the project uses only apt/ROS system
# packages plus the verified project virtual environment.
export PYTHONNOUSERSITE=1
# Restrict ROS 2 discovery to the local machine in this project shell.
# ROS_DOMAIN_ID is left untouched; set EMBODIED_ROS_DISCOVERY_RANGE to override
# discovery scope explicitly without changing unrelated ROS workspaces.
export ROS_AUTOMATIC_DISCOVERY_RANGE="${EMBODIED_ROS_DISCOVERY_RANGE:-LOCALHOST}"

# Keep CPU contention bounded by default so simulation/control/safety streams
# are not starved by foundation-model or software-rendering thread pools.
# Existing explicit overrides are preserved.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-1}"
export LP_NUM_THREADS="${LP_NUM_THREADS:-2}"
export OPENCV_FOR_THREADS_NUM="${OPENCV_FOR_THREADS_NUM:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

hash -r
unset _embodied_root _embodied_had_nounset _embodied_venv_site
