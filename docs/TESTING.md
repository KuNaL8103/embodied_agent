# Testing and Validation — embodied_agent

The repository has verified simulation/ROS 2 integration locally and in
CPU-only CI. Autonomous manipulation, perception nodes, scene graph, planning
services, LLM planner, executive, and benchmark execution are **not yet
implemented**; all benchmark results remain **NOT RUN**.

## 1. Test categories and pytest markers

Configured in `pyproject.toml` (`--strict-markers`):

| Marker | Meaning | Current contents |
| --- | --- | --- |
| `unit` | Fast CPU tests without models/display | Configuration/scenario validation, transforms, trajectory/gripper controllers, contact/safety, rendering-worker queue logic, evaluation hashing/traces, plus architecture-marked tests |
| `architecture` | Boundary/ownership static checks | AST privileged-boundary tests and fixtures; single actuator writer, privileged import gating, fixture isolation, no-object TF publication checks |
| `integration` | ROS 2 integration (requires built workspace + `source scripts/env.sh`) | Existing ROS/interface/env_probe tests; `sim_node` topics/TF/actions/services/safety/reset tests; eval-mode privileged gating/client tests; rendering/ROS camera tests (also marked `render`) |
| `sim` | Headless simulation tests | Simulation core (model, stability, motion, gripper, safety, reset/replay, TF), physics-validation fixture smoke, RGB-D calibration (also `render`) |
| `render` | Offscreen EGL RGB-D rendering tests | Camera calibration/geometry/alignment, ROS RGB-D publication, slow-rendering safety; requires headless EGL |
| `models` | Real pretrained-model inference | Reserved for perception integration; current validation is `scripts/smoke/smoke_05_foundation_models.py` and local LLM smoke 07 |
| `gpu` | Opt-in GPU tests | None implemented in the current baseline; opt-in only |
| `slow` | Prolonged tests (opt-in) | None in the current baseline |
| `mock` | Tests using mocks/fakes | Rendering-worker queue unit test uses a fake renderer |

## 2. Commands

```bash
source scripts/env.sh

# Formatting and lint
ruff check .
ruff format --check .

# Root suites (run after colcon build where ROS actions/services are launched)
pytest -m unit tests
pytest -m architecture tests/architecture
pytest -m "sim and not render" tests
pytest -m render tests
pytest -m "integration and not render" tests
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

# Simulation validation tooling (local evidence under gitignored artifacts/)
python3 scripts/measure_sim_performance.py
python3 scripts/generate_simulation_demos.py
python3 scripts/validate_grasp_physics.py --category cube --seeds 1001,1002,1003,1004,1005 \
  --mode direct --attempt-type calibration --batch-size 5
python3 scripts/validate_grasp_physics.py --category cube --start 1021 --count 20 \
  --mode ros --attempt-type final --batch-size 5 --rtf 1.0
```

`scripts/validate_grasp_physics.py` in ROS mode launches `sim_node` with
`eval_mode:=true` itself unless `--attach` is passed; it runs at most five
episodes per batch by default, writes each episode immediately, and supports
`--run-id`/`--resume` to continue interrupted runs without overwriting evidence.

## 3. Test tiers and CI coverage

| Tier / check | GitHub Actions CI | Local validation | Requirements |
| --- | --- | --- | --- |
| Ruff check + format check | Yes | Yes | Project venv |
| Unit tests (`pytest -m unit`) | Yes | Yes | Project venv |
| Architecture checks (`pytest -m architecture`) | Yes (also in unit) | Yes | Project venv |
| ROS interface generation + 10-package `colcon build` | Yes | Yes | ROS 2 Jazzy, project venv |
| `colcon test` + `colcon test-result` | Yes | Yes | ROS 2 Jazzy, built workspace |
| Non-rendering integration tests (`-m "integration and not render"`) | Yes | Yes | Built workspace, `env.sh`; launches `sim_node` with camera_rate=0 |
| Headless non-rendering simulation tests (`-m "sim and not render"`) | Yes | Yes | Menagerie assets fetch, MuJoCo; no display/EGL context created |
| Rendering/calibration/ROS RGB-D tests (`-m render`) | No (keeps CI lightweight; requires EGL runtime) | Yes | Assets, EGL (`llvmpipe` locally), PIL/NumPy |
| Headless Mink IK smoke (03) | Yes | Yes | Menagerie assets fetch, no display |
| OMPL / py_trees / time-param smoke (04, 08, 09) | Yes | Yes | Project venv |
| MuJoCo RGB-D render smoke (02) | No | Yes | Assets, EGL |
| Open3D RGB-D reconstruction smoke (06) | No | Yes | Assets, EGL, Open3D |
| Real HF models smoke (05) | No (no model weight downloads in CI) | Yes | Pinned HF snapshots, CPU PyTorch, ~2.5 GiB peak RSS |
| Ollama local LLM smoke (07) | No | Yes | User-local Ollama server + `qwen3:1.7b` |
| Contact-physics validation fixture (direct and ROS) | Fixture smoke only via non-rendering sim tests | Full calibration/final runs locally | Assets, MuJoCo, Mink, `sim_node` |
| GPU tests | No | NOT RUN (optional) | GPU + CUDA wheels + telemetry |

CI workflow: `.github/workflows/ci.yml` on official `ros:jazzy-ros-base`
container, `ubuntu-24.04` runner, CPU-only, 45-minute timeout, no secrets, no
model weight downloads. The container installs the headless graphics runtime
libraries (`libegl1`, `libgl1`, `libx11-6`, `libudev1`, `libusb-1.0-0`) and the
standard ROS 2 Jazzy simulation interface packages (`control_msgs`,
`diagnostic_msgs`, `tf2_ros`, `tf2_msgs`) needed by `sim_node`. It runs `scripts/setup_env.sh`, lint/format, unit and
architecture tests, `colcon build`, `colcon test`, `colcon test-result`,
non-rendering integration tests, pinned asset fetch, headless non-rendering
simulation tests, and lightweight Mink/OMPL/py_trees/TOPPRA smoke tests. Remote
CI status for the current commit is verified on `main` before reporting
completion.

## 4. Verified local results

| Check | Result | Details |
| --- | --- | --- |
| `ruff check .` | PASS | `All checks passed!` (Ruff 0.17.7) |
| `ruff format --check .` | PASS | All files formatted |
| `pytest -m unit tests` | PASS | **130 passed** |
| `pytest -m architecture tests/architecture` | PASS | **15 passed** (privileged boundary fixtures/checks + runtime/actuator/import/fixture isolation checks) |
| `pytest -m "sim and not render" tests` | PASS | **12 passed** |
| `pytest -m render tests` | PASS | **7 passed** (local EGL; includes camera calibration and ROS RGB-D publication) |
| `pytest -m sim tests` | PASS | **17 passed** (includes render subset) |
| `pytest -m "integration and not render" tests` | PASS | **9 passed** (2 foundation ROS tests + 5 non-render `sim_node` tests + 2 eval-mode tests) |
| `pytest -m integration tests` | PASS | **11 passed** (local EGL for 2 rendering integration tests) |
| `colcon build --symlink-install` | PASS | **10 packages finished**; configuration/scenario/launch/RViz data installed |
| `colcon test` + `colcon test-result --verbose` | PASS | **22 tests, 0 errors, 0 failures, 0 skipped** |
| Full root pytest (`pytest tests`, collected once) | PASS | **158 passed** locally (includes render/EGL tests) |
| `./scripts/setup_env.sh` idempotent re-run | PASS | Existing pinned packages satisfied; no global installs |
| Environment audit | PASS | WSL2 Ubuntu 24.04.4, Python 3.12.3, ROS Jazzy, NumPy 1.26.4, EGL headless rendering, CPU thermal telemetry unavailable |

Do not sum overlapping selections (architecture tests are also part of `unit`;
`render` tests are also part of `sim` and `integration`) to produce a larger
total. `pytest tests` (no marker filter) runs all non-overlapping collected tests
once; see the local final run log in the completion report/artifacts.

## 5. Simulation, calibration, and validation results

### RGB-D geometric calibration

Measured with the real configured camera (`640x480`, `fovy=45°`) and the
calibration board scene; evidence:
`artifacts/simulation/measurements/camera_calibration.json`.

| Metric | Measured |
| --- | --- |
| Intrinsics | `fx=fy=579.4112549695428`, `cx=319.5`, `cy=239.5` |
| Max analytical calibration error (configured geometry/TF) | `2.12e-13 mm` |
| Max rendered depth error at pixel centers | `0.000124 mm` |
| Max pixel quantization error | `1.504 mm` |
| Max total noise-free back-projection error | **`1.504 mm`** (target ≤ 2 mm) |
| RGB–depth marker alignment | 1716 sampled marker pixels all back-project inside known 6×6×5 cm box bounds |
| Metric depth semantics | Rendered plane at 0.99 m has constant z-depth ≈ 0.990 m; background beyond 5 m maps to invalid 0.0 |

### Controlled contact-physics validation

Frozen thresholds (`config/validation.yaml`, config hash recorded in
`artifacts/simulation/grasp_validation/thresholds_frozen.json`): minimum actual
lift 0.10 m (commanded 0.15 m), hold 1.0 s sim, max object–gripper relative
displacement 0.02 m, ≥1 gripper–object contact with summed normal force ≥0.5 N,
nominal safety throughout, arm final error ≤0.03 rad, post-episode reset.

| Run | Seeds | Mode | Attempts | Successes | Rate | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| Calibration cube | 1001–1005 | direct fixture | 5 | 5 | 100% | lift 0.1495–0.1504 m |
| Calibration cylinder | 1001–1005 | direct fixture | 5 | 5 | 100% | lift 0.1464–0.1474 m |
| Final cube | 1021–1040 | genuine ROS actions/services | 20 | 20 | 100% | lift 0.1496–0.1506 m; rel max 0.0008 m; final err max 0.019 rad |
| Final cylinder | 1041–1060 | genuine ROS actions/services | 20 | 20 | 100% | lift 0.1468–0.1485 m; rel max 0.0032 m; final err max 0.018 rad |

All final attempts preserved evidence under
`artifacts/simulation/grasp_validation/final/`; calibration and earlier
exploratory attempts remain separately under
`artifacts/simulation/grasp_validation/calibration/` and
`artifacts/simulation/explore/`. No final attempts failed; no attempts were
discarded or replaced. The fixture is explicitly disclosed as controlled
ground-truth validation, not autonomous perception-guided manipulation.

### Simulation and controller measurements

Evidence: `artifacts/simulation/measurements/simulation_performance.json` and
`artifacts/simulation/demos/`. Measured locally on CPU-only WSL2 host (Mesa
`llvmpipe`; CPU temperature telemetry unavailable; GPU unused):

| Measurement | Value |
| --- | --- |
| Physics timestep / control period | 0.002 s / 0.01 s sim |
| Direct physics stepping (no rendering) | 7,800–10,920 steps/s; 15.6–21.8× unthrottled real-time factor across runs |
| ROS node wall control frequency (rtf=1) | 99.48 Hz (camera off), 99.35 Hz (1 Hz 640×480), 99.50 Hz (2 Hz 320×240) |
| Real-time factor achieved (6 s windows) | 1.000 (camera off), 0.974 (1 Hz 640×480), 0.963 (2 Hz 320×240) |
| Control jitter mean / max | 0.031 / 0.257 ms (camera off); 0.245 / 4.25 ms (1 Hz 640×480); 0.300 / 4.57 ms (2 Hz 320×240) |
| Offscreen render 640×480 | RGB 151.98 ms mean (124.3–203.4 ms); depth 16.86 ms mean (12.1–23.8 ms); combined 170.92 ms mean |
| Camera publication achieved | 1.00 Hz at 640×480 (1 Hz requested); 1.98 Hz at 320×240 (2 Hz requested); 0 render failures; queue depth ≤1 |
| Observation age (1 Hz 640×480) | 0.20 s sim / 0.204 s wall |
| E-stop latency | 12.7–14.0 ms with camera active; 12.8 ms camera off |
| Cancellation latency | 19.4–20.2 ms with camera active; 15.1 ms camera off |
| Trajectory action demonstration | RMSE 0.00233 rad; max error 0.00558 rad; final error 0.00482 rad; duration 2.49 s sim / 2.52 s wall; succeeded |
| Empty gripper close 0.08→0.0 m | 0.35 s sim; final width 0.00274 m; width error 0.00274 m; reached goal |
| Intermediate gripper 0.04 m | 0.28 s sim; final width 0.03729 m; width error 0.00271 m; reached goal |
| Cube contact stall | width 0.04995 m; effort ~2.50 N; stalled=true; reached_goal=false |
| `sim_node` CPU / RSS | 21–139% of one core depending on camera rendering; 414–633 MiB RSS |
| Direct simulation peak RSS | ~324 MiB |

### Foundation dependency validation (historical, preserved)

Earlier foundation validation remains valid for ROS/Python integration, MuJoCo
rendering, Mink IK (0.2701 mm), OMPL RRT-Connect, Grounding DINO Tiny + SAM 2.1
Hiera Tiny CPU inference, Open3D reconstruction, Ollama/Qwen3 structured output,
py_trees, and TOPPRA; details and historical timings are recorded in
`docs/SETUP.md` and the original smoke result scripts under
`scripts/smoke/`. They are dependency validations, not complete-system
benchmark results.

## 6. Known test limitations

- Rendering/calibration and ROS RGB-D rendering integration tests require
  headless EGL and run locally, not in lightweight CI. Non-rendering simulation
  core, fixture smoke, and simulation ROS interfaces/actions/safety tests run in
  CI.
- Architecture checks combine AST static analysis with runtime ROS graph/service
  and telemetry audits; this is an architectural boundary, not a complete
  security sandbox.
- Validation scripts verify components/dependencies, not a complete autonomous
  manipulation system. No benchmark episodes were executed (all benchmarks NOT
  RUN).
- Optional GPU checks were not run: CUDA PyTorch is not installed; CPU-only
  profile validated. Interactive viewer failure is environment-specific (WSLg).
- Real model tests require downloaded weights (gitignored) and were run
  individually with bounded timeouts; intentionally excluded from CI.
- `py_trees_ros` and a dedicated Franka ROS description are unavailable in the
  current non-admin environment; documented as optional/future.
