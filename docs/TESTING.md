# Testing and Verification — embodied_agent (Task 1)

Task 1 verified the technical foundation with locally executed commands and
genuine dependency smoke tests. Functional autonomous manipulation is not yet
implemented; the benchmark suite and GPU-accelerated profiles remain **NOT RUN**.

## 1. Test categories and pytest markers

Configured in `pyproject.toml` (`--strict-markers`):

| Marker | Meaning | Task 1 contents |
| --- | --- | --- |
| `unit` | Fast CPU tests without models/display | Python helpers, config/profile validation, package metadata, smoke reporting, repo structure, plus architecture-marked tests |
| `architecture` | Privileged-state boundary checks | AST checker positive/negative cases + scan of six autonomous packages |
| `integration` | ROS 2 integration (requires built workspace + `source scripts/env.sh`) | `tests/test_ros_integration.py` (interface generation + venv dependency via `ros2 run env_probe`) |
| `sim` | Headless simulation/robotics tests | Reserved for future Task 2+; Task 1 simulation smoke lives in `scripts/smoke/smoke_02…04,06` |
| `models` | Real pretrained-model inference | Reserved for future Task 4+; Task 1 model smoke is `scripts/smoke/smoke_05_foundation_models.py` (and local LLM smoke 07) |
| `gpu` | Opt-in GPU tests | None implemented in Task 1; `--include-gpu` reports NOT RUN if no tests exist |
| `slow` | Prolonged tests (opt-in) | None in Task 1 |
| `mock` | Tests using mocks/fakes | Marker registered; not needed in Task 1 |

## 2. Commands

```bash
source scripts/env.sh

# Formatting and lint
ruff check .
ruff format --check .

# Root tests (run after colcon build for integration tests)
pytest -m unit tests
pytest -m architecture tests/architecture
pytest -m integration tests

# ROS 2 packages and interfaces
colcon build --symlink-install
colcon test
colcon test-result --verbose

# Tiered runner
./scripts/run_tests.sh --tier unit
./scripts/run_tests.sh --tier architecture
./scripts/run_tests.sh --tier integration
./scripts/run_tests.sh --tier sim
./scripts/run_tests.sh --tier models
./scripts/run_tests.sh --tier all
```

## 3. Test tiers and where they run

| Tier / check | GitHub Actions CI | Local Task 1 verification | Requirements |
| --- | --- | --- | --- |
| Ruff check + format check | Yes | Yes | Project venv |
| Unit tests (`pytest -m unit`) | Yes | Yes | Project venv |
| Architecture boundary checks (`pytest -m architecture`) | Yes (also included in unit) | Yes | Project venv |
| ROS interface generation + 10-package `colcon build` | Yes | Yes | ROS 2 Jazzy, project venv |
| `colcon test` + `colcon test-result` | Yes | Yes | ROS 2 Jazzy, built workspace |
| ROS integration pytest (`pytest -m integration`) | Yes | Yes | Built workspace, sourced `env.sh` |
| Headless Mink IK smoke (03) | Yes | Yes | Menagerie assets fetch, no display |
| OMPL / py_trees / time-param smoke (04, 08, 09) | Yes | Yes | Project venv (no assets/models) |
| MuJoCo RGB-D render smoke (02) | No (keeps CI lightweight; needs EGL) | Yes | Assets, EGL |
| Open3D RGB-D reconstruction smoke (06) | No (uses rendering) | Yes | Assets, EGL, Open3D |
| Real HF models smoke (05) | No (no model weight downloads in CI) | Yes | Pinned HF snapshots, CPU PyTorch, ~2.5 GiB peak RSS |
| Ollama local LLM smoke (07) | No (no Ollama/model download in CI) | Yes | User-local Ollama server + `qwen3:1.7b` |
| GPU tests | No | NOT RUN (optional) | GPU + CUDA wheels + telemetry |

CI workflow: `.github/workflows/ci.yml` on official `ros:jazzy-ros-base`
container, `ubuntu-24.04` runner, CPU-only, 45-minute timeout, no secrets, no
model weight downloads. It triggers on pushes to `main` (the historical `dev`
trigger is retained) and pull requests; routine development does not require pull
requests. It installs OS prerequisites inside the container, runs
`scripts/setup_env.sh`, lint/format, unit + architecture tests, `colcon build`,
`colcon test`, `colcon test-result --verbose`, integration tests, pinned asset
fetch, and lightweight headless smoke tests 03/04/08/09.

**Verified Task 1 CI runs (pre-migration on `dev`):** GitHub Actions runs
[49868117667](https://github.com/KuNaL8103/embodied_agent/actions/runs/49868117667)
(3m44s, commit `93dba7e02e4b2d3e6b628b684b1c81bdf6d337e6`) and
[49869050229](https://github.com/KuNaL8103/embodied_agent/actions/runs/49869050229)
(5m49s, commit `7f7b5f8e6396daf5f44a545d9cb7c47fc0abd161`) passed all steps
(container prerequisites, `setup_env.sh` venv/pip bootstrap, Ruff check/format,
unit tests, architecture checks, colcon build + interface generation, colcon
tests + test-result report, ROS integration tests, pinned asset fetch, and
headless Mink/OMPL/py_trees/TOPPRA smoke tests). Task 1 history was then
fast-forward migrated from `dev` to `main` without rewriting history; `dev` is
preserved, and subsequent commits are verified by CI on `main`.

## 4. Actual verified local results (Task 1)

| Check | Result | Details |
| --- | --- | --- |
| `ruff check .` | PASS | `All checks passed!` (Ruff 0.17.7) |
| `ruff format --check .` | PASS | All files formatted (Ruff 0.17.7) |
| `pytest -m unit tests` | PASS | **81 passed**, 2 deselected (`tests/test_environment_config.py`, `test_config_validation.py`, `test_resource_profiles.py`, `test_package_metadata.py`, `test_smoke_reporting.py`, `test_repository_structure.py`, and architecture tests marked unit) |
| `pytest -m architecture tests/architecture` | PASS | **10 passed** (repository scan + positive/negative fixtures/cases) |
| `pytest -m integration tests` | PASS | **2 passed** (ROS env + generated interfaces; `ros2 run env_probe` venv dependency proof) |
| `colcon build --symlink-install` | PASS | **10 packages finished**; `embodied_interfaces` generated via `rosidl`; built after sourcing `scripts/env.sh` |
| `colcon test` + `colcon test-result --verbose` | PASS | **22 tests, 0 errors, 0 failures, 0 skipped** per `colcon test-result` (interface generation test + 9 package scaffold test suites) |
| `./scripts/setup_env.sh` idempotent re-run | PASS | Existing pinned packages satisfied; imports verified; no global installs |
| Environment audit | PASS | `artifacts/env_audit.json`; WSL2 Ubuntu 24.04.4, Python 3.12.3, ROS Jazzy, Ollama 0.40.22 with `qwen3:1.7b` detected |

Detail: `colcon test-result` reports 22 test entries = 1 CTest entry wrapping the
interface pytest run + 3 interface test functions + 9 Python package test files
× 2 tests each = 22. Direct root `pytest` without `-m` runs 83 tests (81 unit +
2 integration): **83 passed**. No failures/errors/skips were present.

## 5. Smoke-test results (all 9 mandatory categories)

Evidence is written under gitignored `artifacts/task_1/`; aggregated table also
available at `artifacts/task_1/smoke_summary.md`.

| # | Smoke test | Dependency / backend | Status | Actual result summary | Runtime | Evidence (gitignored) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | ROS 2 + Python integration | ROS 2 Jazzy, `rclpy`, venv bridge, CPU | **PASS** | 10 packages listed; 3 custom interfaces shown; `ros2 run embodied_bringup env_probe` succeeded in 2.040 s wall; pydantic 2.14.4 imported from `.venv` while node interpreter was `/usr/bin/python3` (shebang `#!/usr/bin/python3`); rclpy from `/opt/ros/jazzy`; clean shutdown; NumPy 1.26.4 apt | 8.643 s | `artifacts/task_1/ros_integration/` |
| 2 | MuJoCo + Franka Panda | MuJoCo 4.0.1, Menagerie commit `c78175e…`, CPU physics + EGL (`llvmpipe`) | **PASS** | Model loaded (13 joints incl. 7 arm + 2 fingers + 4 free objects, 8 actuators); 1000 steps → t=2.000 s finite, 28,009 steps/s; RGB 640x480 uint8 avg 182.70 ms; depth float32 metric avg 27.01 ms; depth 0.667–76.076 m; colored fixture objects visible; peak RSS 491.28 MiB; optional GLFW viewer probe FAIL (20 s timeout, terminated) | 32.213 s | `artifacts/task_1/sim/` |
| 3 | Mink IK | Mink 1.4.0, MuJoCo 4.0.1, `daqp`, frame `hand`, CPU | **PASS** | Offset reachable target reached in 2 iterations (9.80 ms): position error 0.2701 mm, orientation error 5.976e-5 rad; all joints within limits; finite | 4.111 s | `artifacts/task_1/mink/` |
| 4 | OMPL motion planning | Official OMPL 2.0.3 wheel, RRT-Connect, 7-DOF, CPU | **PASS** | Path found in 2.92 ms with 7 states, length 2.581 rad; 164 validity-checker calls; explicit invalid obstacle midpoint rejected; 126 interpolated segment samples checked, 0 invalid; endpoints match; bounds respected | 0.031 s | `artifacts/task_1/ompl/` |
| 5 | Foundation-model inference | Transformers 4.57.6, Grounding DINO Tiny rev `a2bb814d…`, SAM 2.1 Hiera Tiny rev `de431c40…`, torch 2.6.0+cpu, CPU only | **PASS** | 5 deduplicated detections (blue container 0.872, red cube 0.796, yellow block 0.685, green block 0.684, table 0.673); DINO load 1.79 s, inference 42.55 s; SAM 2.1 load 0.33 s, inference 16.65 s; all 5 masks non-empty and aligned (mask areas 16155, 1987, 1934, 2840, 104812 px); sequential load/release; peak RSS 2470.05 MiB; CPU-only (`cuda.is_available=False`) | 84.778 s | `artifacts/task_1/perception/` |
| 6 | Open3D RGB-D reconstruction | `open3d-cpu` 0.20.0, CPU headless | **PASS** | 228,113 workspace metric points from RGB-D; 16,661 statistical outliers removed (211,452 kept); plane RANSAC 100,450 inliers, z mean 0.26069 m, std 0.00039 m, 0.78 mm from known tabletop plane z=0.26 m; 100,058 table-region inliers; known red cube points 99.90% within +2 cm box; PLY saved (16,165 points, 388,108 bytes) | 5.399 s | `artifacts/task_1/open3d/` |
| 7 | Ollama local LLM structured output | Ollama 0.40.22, local loopback `127.0.0.1:11434`, Qwen3 `qwen3:1.7b` Q4_K_M, Pydantic 2.14.4, CPU | **PASS** | Schema-guided `/api/chat` with `think:false`, `num_gpu:0`: returned `{"skill":"pick","target_object":"red cube","reference_object":"blue container","relation":null}`; Pydantic validated; 4 invalid cases rejected (extra field, unknown skill, empty target, invalid relation); wall 49.23 s (load 38.84 s, eval 8.30 s, 28 tokens, 3.375 tok/s) in first run with pre-started service; standalone auto-start rerun spawned/terminated its own server, wall 162.08 s under concurrent CPU test load (load 133.30 s, eval 13.23 s, 2.116 tok/s); `size_vram=0` (CPU-only); model size 1,886,629,395 bytes; unloaded after (`/api/ps` empty); GPU memory used 0 MiB before/after; script peak RSS 36.12/35.61 MiB; 4B tags verified available | 56.406 s first; 186.865 s auto-start rerun | `artifacts/task_1/ollama/` |
| 8 | Behavior-tree compatibility | `py-trees` 2.6.0, CPU; `py_trees_ros` checked | **PASS** | Sequence(memory=True)[Success, Selector(memory=False)[Failure, Success]] → SUCCESS on two ticks; leaf tick counts = 2 each; failing sequence → FAILURE with later child untouched; all-fail selector → FAILURE; `py_trees_ros` not importable (apt candidate `2.6.0-1noble.20261105.102359`, needs admin) | 0.847 s | `artifacts/task_1/py_trees/` |
| 9 | Trajectory time parameterization | TOPPRA 0.6.11 (selected), Ruckig 0.19.4 evaluated, CPU | **PASS** | TOPPRA with `ParametrizeConstAccel` on 7-DOF 3-waypoint spline: duration 0.8716 s; 201 samples; timestamps strictly increasing; finite; endpoints consistent; max vel 1.2101 rad/s (limit 1.5), max accel 3.0000 rad/s² (limit 3.0, 1% numerical tolerance); Ruckig also passed point-to-point check (duration 1.1696 s) but was removed after selecting TOPPRA; no dedicated Franka ROS description found | 4.879 s eval run; 8.681 s rerun after Ruckig removal | `artifacts/task_1/time_parameterization/` |

## 6. Known test limitations

- **Architecture tests are static (AST) only** in Task 1. They prove the current
  scaffold autonomous packages do not import/reference privileged modules,
  `GetGroundTruth`, `/sim_eval/` or `/eval/` interfaces, and that the checker
  detects negative fixtures while ignoring comments/docstrings. They do **not**
  establish runtime ROS graph/service isolation; runtime audits must be added
  once nodes exist.
- **Smoke tests validate dependencies/foundations**, not a complete manipulation
  system. No benchmark episodes were executed (all benchmarks NOT RUN).
- **Optional GPU checks were not run**: CUDA PyTorch is not installed; CPU-only
  profile validated. Interactive viewer failure is environment-specific (WSLg).
- **Real model tests require downloaded weights** (gitignored) and were run
  individually with bounded timeouts; they are intentionally excluded from CI.
- `py_trees_ros` and a dedicated Franka ROS description are unavailable in the
  current non-admin environment; documented as future/optional.
