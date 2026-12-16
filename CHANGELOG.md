# Changelog

All notable changes to `embodied_agent` are documented in this file.
Task 1 is the initial repository milestone.

## [0.1.0] - 2026-12-16 — Task 1: Repository initialization, environment audit, architecture and CI

### Added

- Repository hygiene: Apache-2.0 `LICENSE`, `.gitignore`, `README.md`,
  `AGENTS.md`, `CLAUDE.md`, `CHANGELOG.md`, `pyproject.toml`.
- Environment tooling: `scripts/audit_env.sh`, `scripts/setup_env.sh`,
  `scripts/env.sh`, `scripts/fetch_assets.sh`, `scripts/download_models.sh`,
  `scripts/run_tests.sh`.
- Pinned Python requirements under `requirements/` (base, CPU/CUDA PyTorch,
  dev, constraints) with `open3d-cpu`, MuJoCo 4.0.1, Mink 1.4.0, OMPL 2.0.3,
  TOPPRA 0.6.11, Transformers 4.57.6, PyTorch 2.6.0+cpu, pydantic 2.14.4,
  py-trees 2.6.0.
- ROS 2 Jazzy workspace with 10 packages under `src/`:
  `embodied_interfaces` (ament_cmake/rosidl), and ament_python scaffolds for
  `embodied_sim`, `embodied_motion`, `embodied_perception`, `embodied_scene`,
  `embodied_skills`, `embodied_task_planning`, `embodied_executive`,
  `embodied_bringup`, `embodied_eval`.
- Provisional v0 custom interfaces: 6 messages, 8 services (including
  evaluation-only `GetGroundTruth.srv`), 5 actions.
- Diagnostic `env_probe` node in `embodied_bringup` proving `ros2 run` access to
  venv-only `pydantic` through the `scripts/env.sh` site-packages bridge.
- YAML configuration for robot, simulation, perception, and resource profiles
  (`cpu_only`, `gpu_split`, `gpu_full`) with validation helpers/tests.
- Task 1 dependency smoke test scripts (`scripts/smoke/smoke_01…09`) and
  result aggregation/reporting helpers.
- AST-based privileged-state boundary architecture tests with isolated,
  documented negative/positive fixtures.
- Benchmark architecture: disjoint development/held-out seeds, three profiles,
  11 instruction families, metric definitions, and ablations A1–A6 (all
  unexecuted / NOT RUN).
- Documentation: `docs/ARCHITECTURE.md` (decisions D1–D12),
  `docs/SETUP.md`, `docs/INTERFACES.md`, `docs/TESTING.md`,
  `docs/BENCHMARKS.md`, `docs/TROUBLESHOOTING.md`, `docs/ROADMAP.md`, and small
  genuine synthetic smoke images under `docs/media/`.
- GitHub Actions CI workflow (`.github/workflows/ci.yml`) on official
  `ros:jazzy-ros-base` container running Ruff, unit/architecture tests, colcon
  build/test, ROS integration tests, and lightweight CPU headless smoke tests.

### Verified in Task 1

- All 10 ROS 2 packages build; custom interfaces generate and are queryable via
  `ros2 interface show`; `colcon test` passes package tests.
- GitHub Actions CI (`.github/workflows/ci.yml`) verified green on `dev`
  (run 49868117667, 3m44s); earlier failed CI runs were fixed by adding
  headless graphics runtime libraries and removing a fragile `python3-venv`
  apt dependency from the container setup.
- Environment audit records WSL2 Ubuntu 24.04.4, Python 3.12.3, ROS 2 Jazzy,
  NumPy 1.26.4 ABI baseline, RTX 4050 Laptop 6 GiB GPU, EGL rendering, missing
  CPU thermal telemetry, and user-local Ollama 0.40.22.
- Genuine smoke tests passed: ROS/venv integration, MuJoCo Franka Panda
  1000-step simulation + RGB-D rendering, Mink IK, OMPL RRT-Connect, real CPU
  Grounding DINO Tiny + SAM 2.1 Hiera Tiny inference, Open3D RGB-D
  reconstruction, local Ollama/Qwen3 structured output, py_trees execution, and
  TOPPRA time parameterization (Ruckig evaluated for comparison).

### Known limitations (documented, non-blocking for Task 1)

- Functional robotics nodes (sim_node, safety, perception, scene, motion,
  skills, planner, executive, eval) are planned for Tasks 2–9; Task 1 provides
  package scaffolds and verified foundations only.
- CPU thermal telemetry is unavailable; GPU-heavy workloads were not run.
- GPU-accelerated PyTorch/inference was not installed or validated; CPU-only
  profile validated.
- Optional WSLg GLFW interactive viewer probe timed out (headless EGL rendering
  verified); `py_trees_ros` requires admin apt install; no dedicated
  `franka_description` package found; OMPL 2.0.3 emits benign shutdown leak
  diagnostics; Ruckig evaluated then removed after selecting TOPPRA.

### Changed

- **Git workflow migration:** Task 1 history originally developed on `dev` was
  fast-forwarded to `main` (no history rewrite; `dev` preserved without deletion).
  Permanent workflow adopted: all future development takes place directly on
  `main`; verified tasks are committed and pushed directly to `origin/main`;
  routine development does not require pull requests; `README.md` is updated
  after every task; Task 10 creates the final stable release directly from
  `main` without requiring a development-branch merge.
