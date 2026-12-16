# Changelog

All notable changes to `embodied_agent` are documented in this file.

## [0.1.0] - 2026-12-16 — Validated foundation release

Initial public foundation for the training-free language-guided robotic
manipulation framework.

### Added

- Repository hygiene and project documentation: Apache-2.0 `LICENSE`, `.gitignore`,
  `README.md`, `pyproject.toml`, architecture/setup/interfaces/testing/benchmark/
  troubleshooting/roadmap documentation, and small synthetic validation images
  under `docs/media/`.
- Reproducible environment tooling: `scripts/audit_env.sh`,
  `scripts/setup_env.sh`, `scripts/env.sh`, `scripts/run_tests.sh`,
  `scripts/fetch_assets.sh`, and `scripts/download_models.sh`.
- Pinned Python requirements under `requirements/` for Ubuntu 24.04 / Python 3.12
  / ROS 2 Jazzy: MuJoCo 4.0.1, Mink 1.4.0, OMPL 2.0.3, TOPPRA 0.6.11,
  Transformers 4.57.6, PyTorch 2.6.0+cpu, TorchVision 0.21.0+cpu, Open3D CPU
  0.20.0, Pydantic 2.14.4, py_trees 2.6.0, and related libraries.
- ROS 2 Jazzy colcon workspace with 10 packages under `src/`:
  `embodied_interfaces` (`ament_cmake`/`rosidl`) and `ament_python` packages
  `embodied_sim`, `embodied_motion`, `embodied_perception`, `embodied_scene`,
  `embodied_skills`, `embodied_task_planning`, `embodied_executive`,
  `embodied_bringup`, and `embodied_eval`.
- Provisional v0 custom interfaces: 6 messages, 8 services (including an
  evaluation-only `GetGroundTruth` service), and 5 actions.
- Diagnostic `env_probe` node demonstrating `ros2 run` access to venv-only
  Pydantic through the project environment bridge.
- YAML configuration for robot, simulation, perception, and resource profiles
  (`cpu_only`, `gpu_split`, `gpu_full`) with schema/rule validation helpers and
  tests.
- Dependency and functional validation scripts covering ROS 2 integration,
  MuJoCo Franka Panda simulation and RGB-D rendering, Mink IK, OMPL motion
  planning, Grounding DINO Tiny + SAM 2.1 Hiera Tiny CPU inference, Open3D RGB-D
  reconstruction, local Ollama/Qwen3 structured output, py_trees behavior trees,
  and TOPPRA trajectory timing, plus result aggregation/reporting helpers.
- AST-based privileged-state boundary architecture tests with isolated,
  documented positive/negative fixtures.
- Benchmark architecture: disjoint development/held-out seeds, smoke/standard/
  extended episode profiles, 11 instruction families, metric definitions, and
  planned ablation configurations. All benchmark results remain **NOT RUN**.
- GitHub Actions CI workflow on official `ros:jazzy-ros-base` container covering
  Ruff lint/format, unit and architecture tests, ROS interface generation,
  `colcon build`, `colcon test`, test-result reporting, ROS integration tests,
  and lightweight CPU headless validation.

### Validated

- All 10 ROS 2 packages build; custom interfaces generate and are queryable via
  `ros2 interface show`; `colcon test` passes package tests.
- GitHub Actions CI passes on `main` with CPU-only execution and no model weight
  downloads in CI.
- Environment audit records WSL2 Ubuntu 24.04.4, Python 3.12.3, ROS 2 Jazzy,
  NumPy 1.26.4 ABI baseline, RTX 4050 Laptop 6 GiB GPU, headless EGL rendering,
  unavailable CPU thermal telemetry, and user-local Ollama 0.40.22.
- Functional validation passed for CPU-only ROS/Python integration, MuJoCo
  Franka Panda physics/rendering, Mink IK, OMPL RRT-Connect, Grounding DINO Tiny
  + SAM 2.1 inference, Open3D reconstruction, schema-guided local LLM symbolic output, py_trees
  behavior trees, and TOPPRA trajectory timing.

### Known limitations

- Functional robotics nodes (`sim_node`, safety, perception, scene, motion,
  skills, planner, executive, evaluation) are planned but not implemented; this
  release provides the validated foundation, package scaffolds, and compiled
  provisional interfaces only.
- CPU thermal telemetry is unavailable; GPU-heavy workloads were not run.
- GPU-accelerated PyTorch/inference is specified in optional requirement files
  but was not installed or validated; CPU-only profile was validated.
- Optional WSLg GLFW interactive viewer probe timed out (headless EGL rendering
  validated); `py_trees_ros` requires an admin apt install; no dedicated
  `franka_description` package was found; OMPL 2.0.3 emits benign shutdown leak
  diagnostics; Ruckig was evaluated then removed after selecting TOPPRA; SAM 2.1
  emits a model-type warning through Transformers while producing valid masks.
- All benchmark results are **NOT RUN**; no quantitative manipulation
  performance is claimed.
