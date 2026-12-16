# Python dependency specifications

- `base.txt`: pinned runtime libraries verified for Ubuntu 24.04 / Python 3.12 / ROS 2 Jazzy (robotics, perception, geometry, planning, local LLM schema, behavior trees, analysis).
- `torch-cpu.txt`: CPU-only PyTorch wheel from the official PyTorch CPU index (validated profile).
- `torch-cu124.txt`: optional CUDA 12.4 PyTorch wheel for future GPU profile validation.
- `dev.txt`: pinned `pytest` and `ruff`.
- `constraints.txt`: verified transitive constraints for the CPU environment.

Install through `scripts/setup_env.sh`; do not use `sudo pip`. NumPy is pinned to
`1.26.4` to match the Ubuntu 24.04 / ROS 2 Jazzy system package and avoid ABI
conflicts. Foundation-model weights and MuJoCo assets are not Python packages
and are managed by `scripts/download_models.sh` and `scripts/fetch_assets.sh`.
