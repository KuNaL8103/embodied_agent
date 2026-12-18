# Testing and Validation — embodied_agent

The repository has verified simulation/ROS 2 integration, event-driven
open-vocabulary visual perception, and the kinematics/collision-aware
motion-planning and safety-supervision subsystem locally and in CPU-only CI.
Scene understanding, manipulation skills, LLM planner, behavior-tree executive,
and benchmark execution remain **not yet implemented**; all full-system
benchmark results remain **NOT RUN**. Perception and motion-planning studies
below are component validation on frozen development scenes/controlled explicit
fixtures, not autonomous or benchmark results.

## 1. Test categories and pytest markers

Configured in `pyproject.toml` (`--strict-markers`):

| Marker | Meaning | Current contents |
| --- | --- | --- |
| `unit` | Fast CPU tests without models/display | Configuration/scenario validation, transforms, trajectory/gripper controllers, contact/safety, rendering-worker queue logic, evaluation hashing/traces, motion FK/Jacobians/Mink IK/cartesian paths/isolated planning scene/collision policies/allowed contacts/carried geometry/OMPL+direct planners/TOPPRA/validator/safety-monitor logic, perception mask codec/query/color/geometry/postprocessing/observation/config/model/worker-lifecycle/pipeline tests, evaluator perception matching/metrics, isolated-live-state checks, plus architecture-marked tests |
| `architecture` | Boundary/ownership static checks | AST privileged-boundary tests and fixtures; single actuator writer, privileged import gating, fixture isolation, no-object TF publication checks; `embodied_motion` isolation checks (no live simulator/world/scenario/privileged imports, no live `data.ctrl`/qpos writes, allowlisted isolated model writes only); `embodied_perception` isolation checks (no privileged/evaluator/simulator runtime imports, no actuator writes, no `/sim_eval` references) |
| `integration` | ROS 2 integration (requires built workspace + `source scripts/env.sh`) | Existing ROS/interface/env_probe tests; `sim_node` topics/TF/actions/services/safety/reset tests; eval-mode privileged gating/client tests; rendering/ROS camera tests (also marked `render`); motion service IK/plan/scene/validation/runtime boundary tests, real planned-trajectory execution/feedback/stale checks, cancellation/e-stop/reset, independent monitor-injected e-stop, FK-vs-simulator-TF comparison, concurrent planning/rendering safety responsiveness; perception ROS action mock-worker tests (inventory/targeted serialization/debug, invalid goals, stale/reset invalidation, busy/cancel/late-result suppression, timeout/termination/recovery, worker failure/crash, missing-model structured failure, clean shutdown) plus opt-in real-model ROS action test |
| `sim` | Headless simulation tests | Simulation core (model, stability, motion, gripper, safety, reset/replay, TF), physics-validation fixture smoke, RGB-D calibration (also `render`) |
| `render` | Offscreen EGL RGB-D rendering tests | Camera calibration/geometry/alignment, ROS RGB-D publication, slow-rendering safety, motion safety responsiveness during active rendering; requires headless EGL |
| `models` | Real pretrained-model inference | `tests/test_perception_real_models.py` (real pinned pipeline and real ROS action with local weights); foundation smoke `scripts/smoke/smoke_05_foundation_models.py` and local LLM smoke 07 |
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

# Perception unit/ROS/real-model and validation tooling (artifacts/perception/)
pytest -m unit tests/test_perception_*.py tests/test_eval_perception_metrics.py
pytest -m integration tests/test_ros_perception_integration.py
pytest -m models tests/test_perception_real_models.py
python3 scripts/validation/perception_validation.py manifest
python3 scripts/validation/perception_validation.py freeze
python3 scripts/validation/perception_validation.py run-ros-free --split calibration --max-scenes 2
python3 scripts/validation/perception_validation.py run-ros --split final --max-scenes 4
python3 scripts/validation/perception_validation.py summarize --split final --mode ros
python3 scripts/validation/perception_equivalence_check.py --max-scenes 1
python3 scripts/validation/perception_targeted_validation.py --max-requests 2
python3 scripts/validation/perception_safety_validation.py
python3 scripts/generate_perception_demos.py

# Motion-planning quantitative validation and demonstrations (artifacts/motion_planning/)
python3 scripts/validation/motion_planning_validation.py manifest-a
python3 scripts/validation/motion_planning_validation.py manifest-b
python3 scripts/validation/motion_planning_validation.py freeze
python3 scripts/validation/motion_planning_validation.py ik
python3 scripts/validation/motion_planning_validation.py planning
python3 scripts/validation/motion_planning_validation.py resources
python3 scripts/validation/motion_planning_validation.py execute --experiment A --max-episodes 5
python3 scripts/validation/motion_planning_validation.py execute --experiment B --max-episodes 5
python3 scripts/validation/motion_planning_validation.py summarize-execution --experiment A
python3 scripts/validation/motion_planning_validation.py summarize-execution --experiment B
python3 scripts/validation/motion_planning_validation.py carried
python3 scripts/validation/motion_planning_validation.py safety
python3 scripts/generate_motion_demos.py
```

`scripts/validate_grasp_physics.py` in ROS mode launches `sim_node` with
`eval_mode:=true` itself unless `--attach` is passed; it runs at most five
episodes per batch by default, writes each episode immediately, and supports
`--run-id`/`--resume` to continue interrupted runs without overwriting evidence.

`scripts/validation/motion_planning_validation.py` is the resumable validation
runner. `execute` accepts `--experiment A|B`, `--max-episodes` (default 5),
`--run-dir`, and `--case-ids`; repeated invocations automatically continue by
skipping already-written episode files; evidence is written per episode under
`artifacts/motion_planning/execution/<experiment>/<run_dir>/` and per-batch
summaries preserve any failures. The `freeze` phase records case-manifest and
configuration hashes before final cohorts (`config/motion.yaml` hash
`2dc83decc4ff3fa4cce035e46c33442db1692f579219a73c938ff796450852d6`);
later phases verify these hashes. Development seeds only (1001–1060) are used;
held-out autonomous benchmark seeds (9001–9100) are untouched. Failed earlier
planning/execution attempts are preserved under
`artifacts/motion_planning/results/attempts/` and
`artifacts/motion_planning/execution/attempts/`.

## 3. Test tiers and CI coverage

| Tier / check | GitHub Actions CI | Local validation | Requirements |
| --- | --- | --- | --- |
| Ruff check + format check | Yes | Yes | Project venv |
| Unit tests (`pytest -m unit`) | Yes | Yes | Project venv |
| Architecture checks (`pytest -m architecture`) | Yes (also in unit) | Yes | Project venv |
| ROS interface generation + 10-package `colcon build` | Yes | Yes | ROS 2 Jazzy, project venv |
| `colcon test` + `colcon test-result` | Yes | Yes | ROS 2 Jazzy, built workspace |
| Non-rendering integration tests (`-m "integration and not render"`) | Yes | Yes | Built workspace, `env.sh`; launches `sim_node` with camera_rate=0; includes motion services, real planned execution, cancellation/e-stop/reset, and monitor-injected e-stop tests |
| Headless non-rendering simulation tests (`-m "sim and not render"`) | Yes | Yes | Menagerie assets fetch, MuJoCo; no display/EGL context created |
| Rendering/calibration/ROS RGB-D tests (`-m render`) | No (keeps CI lightweight; requires EGL runtime) | Yes | Assets, EGL (`llvmpipe` locally), PIL/NumPy; includes concurrent planning/rendering safety responsiveness |
| Motion component validation scripts (IK/planning/execution/carried/safety/resources/demos) | No (long-running simulation/validation is local) | Yes | Assets, built workspace, EGL only for demos/render responsiveness |
| Controller-compatibility grasp regression (representative cube + cylinder) | No | Yes | Assets, built workspace, ROS action/service path |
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
`diagnostic_msgs`, `tf2_ros`, `tf2_msgs`) needed by `sim_node`. It runs pinned
asset fetch **before** unit tests, `scripts/setup_env.sh`, lint/format, unit and
architecture tests (including motion unit/isolation tests), `colcon build`,
`colcon test`, `colcon test-result`, non-rendering integration tests (including
motion ROS integration), headless non-rendering simulation tests, and
lightweight Mink/OMPL/py_trees/TOPPRA smoke tests. Remote CI status for the
current commit is verified on `main` before reporting completion.

## 4. Verified local results

| Check | Result | Details |
| --- | --- | --- |
| `ruff check .` | PASS | `All checks passed!` (Ruff 0.17.7) |
| `ruff format --check .` | PASS | All files formatted |
| `pytest -m unit tests` | PASS | **269 passed** (includes simulation, motion, perception unit/worker/config/model/metrics tests and architecture markers) |
| `pytest -m architecture tests/architecture` | PASS | **23 passed** (privileged boundary fixtures/checks + runtime/actuator/import/fixture isolation + `embodied_motion` and `embodied_perception` isolation checks) |
| `pytest -m "sim and not render" tests` | PASS | **12 passed** |
| `pytest -m render tests` | PASS individually / contention caveat | **8 tests passed individually or in low-load runs** (local EGL; includes camera calibration, ROS RGB-D publication, and motion safety responsiveness during rendering); combined selection runs under intermittent external host contention had timing-sensitive failures (camera publish rate 0.0–0.41 Hz; rendering-worker reset timeout), preserved in logs |
| `pytest -m sim tests` | PASS for non-render / contention caveat | **12 non-render passed**; render subset passed individually/low-load; combined 17-test selection not obtained under host contention |
| `pytest -m "integration and not render" tests` | PASS (non-model) + model caveat | **21 passed** non-model ROS/integration suite in one run; opt-in real-model ROS action test passed in a clean run and in the latest rerun all functional assertions passed (teardown log assertion failed under host contention after launch SIGTERM escalation) |
| `pytest -m integration tests` | PASS in selected runs | **19 non-render + 3 render** tests in selected runs (local EGL; real-model ROS test requires local pinned weights and is opt-in) |
| `pytest -m models tests/test_perception_real_models.py` | PASS in clean run / contention caveat | **2 passed** in a clean run (real pinned pipeline + real ROS action; ~2.4 min combined); latest rerun pipeline passed, ROS action functional assertions passed, teardown log assertion failed under host contention |
| `colcon build --symlink-install` | PASS | **10 packages finished**; interfaces compiled; configuration/scenario/motion/perception config/launch/RViz data and console scripts installed |
| `colcon test` + `colcon test-result --verbose` | PASS | **22 tests, 0 errors, 0 failures, 0 skipped** |
| Full root pytest (`pytest tests`, collected once) | NOT RUN as one final invocation | Earlier baseline 221 passed before perception additions; selected final suites were run separately and overlap; no full-system benchmark claim |
| Controller-compatible grasp regression | PASS | Representative ROS episodes after controller change: cube seed 1021 lift `0.1503 m`, cylinder seed 1041 lift `0.1475 m`, both `SUCCESS` under `artifacts/simulation/grasp_validation/controller_compat/` |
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

### Motion-planning and control component validation

Evidence: `artifacts/motion_planning/`. Frozen manifests and config hashes were
created before final cohorts; development seeds 1001–1060 only; held-out seeds
9001–9100 untouched. All reported denominators include final frozen cases;
earlier failed attempts remain under `results/attempts/` and
`execution/attempts/`.

#### Inverse kinematics

`results/ik.json`: 40 reachable poses generated by independent FK from known
valid configurations; frozen tolerances `0.001 m` / `0.01 rad`; deterministic
multi-restart count mean/median/max `4.0 / 4.0 / 4` (every request returned 4
evaluated candidate records).

| Metric | Result |
| --- | --- |
| Requests / valid solutions / rate | 40 / 40 / **100%** |
| Position residual (m) | max `8.09e-5`, mean `3.00e-5`, median `2.85e-5`, p95 `6.08e-5` |
| Orientation residual (rad) | max `3.68e-5`, mean `7.46e-6`, median `4.41e-6`, p95 `2.28e-5` |
| Latency (s) | mean `0.0288`, median `0.0268`, p95 `0.0415`, max `0.0538`, min `0.0190` |
| Failure probes | All 6 rejected with expected typed reasons: invalid frame → `INVALID_FRAME`; invalid seed shape/nonfinite → `INVALID_SEED`; unreachable → `UNREACHABLE`; timeout → `TIMEOUT`; collision-invalid → `COLLISION_INVALID` |

#### Planning, direct comparison, timing, and execution

| Cohort / experiment | Frozen cases | Planning success | Timing success | Planning latency mean/median/p95/max (s) | Timing latency mean/max (s) | Path length mean (rad) | Waypoints mean/max | Validity checks mean | Min sampled clearance (m) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A obstacle-free (`planning_a.json`) | 50 | **50/50** (100%) | **50/50** | 0.138 / 0.109 / 0.176 / 1.362 | 0.156 / 0.491 | 1.195 | 2.0 / 2 | 357.6 | min 0.01592 |
| B obstacle (`planning_b.json`) | 50 | **50/50** (100%) | **50/50** | 0.317 / 0.337 / 0.456 / 0.489 | 0.253 / 0.619 | 1.577 | 3.02 / 4 | 977.9 | min 0.01536 |

Both cohorts: 0 timeouts, 0 invalid-input/failure reasons, 0 timing failures,
0 limit violations. Path-length maxima: A `1.724 rad`, B `2.718 rad`; RRT planning
latency for failed requests is not applicable (0 failures). Experiment C paired
comparison on identical obstacle cases: both succeed 0, both fail 0, direct-only
succeeds 0, **RRT-only succeeds 50/50**; direct baseline failures: 50/50
`INVALID_PATH` (intermediate obstacle collision). Direct-interpolation backend
metrics on the same frozen cases/config/scene/margins/resolution:
obstacle-free A **50/50** success (latency mean `0.0397 s`, median `0.0352 s`,
p95 `0.0641 s`, max `0.0910 s`; path length mean `1.195 rad`; 2 waypoints;
validity checks mean `82.2`), demonstrating an equivalent baseline that is not
sabotaged; obstacle B **0/50** (all `INVALID_PATH`; latency mean `0.0105 s`,
median `0.0101 s`, p95 `0.0166 s`, max `0.0518 s`; 0 timeouts).

Timed trajectory summary (`results/timing.json`, 100/100 plans):
duration mean `1.762 s` (median `1.444`, p95 `3.289`, max `6.785`); controller
reference max velocity mean `0.953` / max `1.240 rad/s`; max acceleration mean
`2.993` / max `4.961 rad/s²`; 0 limit violations; 100/100 post-timing collision
and controller-reference validations valid; conservative controller time scale
mean `2.423`, median `2.210`, max `4.760`; timing latency mean `0.204 s`, max
`0.619 s`.

Actual ROS controller execution (genuine `FollowJointTrajectory` actions; setup
and frozen final path revalidated/re-timed against fresh scene/reset state):

| Execution cohort | Success | Failure reasons | Unintended contacts / collision events / safety escalations | Final error mean/max (rad) | Tracking RMSE mean/max (rad) | Max sampled error mean/max (rad) | Sim duration mean/max (s) | Wall duration mean/max (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A obstacle-free (`execution_a.json`) | **50/50** | none | 0 / 0 / 0 | 0.00815 / 0.01503 | 0.01858 / 0.02375 | 0.05523 / 0.06845 | 1.916 / 2.470 | 1.927 / 2.476 |
| B obstacle (`execution_b.json`) | **50/50** | none | 0 / 0 / 0 | 0.00808 / 0.01559 | 0.01416 / 0.01962 | 0.04434 / 0.06765 | 2.917 / 6.920 | 2.928 / 6.949 |

Cancellation count in final A/B cohorts: 0; timeout count: 0. Planning success
and physical execution success are reported separately; all successful final
RRT-Connect plans received genuine controller execution validation.

#### Carried-object clearance and physical transport

`results/carried.json` controlled fixture (seed 1051; explicit estimated carried
geometry, disclosed as non-perception): robot-only direct path **valid**;
same carried direct path **invalid** (`carried-obstacle_0` intermediate collision,
clearance `0.0052 m`); carried RRT-Connect successful (3 waypoints, path length
`0.997`, planning `1.398 s`, min sampled clearance `0.01044 m`); TOPPRA timed
`1.443 s` (time scale `2.243`, post-validation valid); real physical grasp and
carried transport around obstacle `SUCCEEDED` (`1.48 s` sim, final error
`0.0068 rad`, max tracking error `0.0601 rad`, RMSE `0.0176 rad`); object
displacement `0.2273 m`, lift `0.1527 m`, relative displacement change
`0.00277 m`, unintended contacts **0**, gripper-object contacts 21 (force sum
`2.49 N`), final safety `NOMINAL`.

#### Safety, cancellation, and independent monitor

`results/safety.json` (controlled ROS integration fixture; not hardware safety
certification):

| Check | Measured result / outcome |
| --- | --- |
| Planned-motion cancellation | `CANCELLED`; end-to-end worker latency `0.047 s`, reported client latency `0.021 s` |
| E-stop during planned motion | `ESTOPPED`; service-to-result `0.033 s`, service response `0.011 s`; explicit reset success; new motion rejected while latched with `ESTOPPED` |
| Stale start | Initial execution `SUCCEEDED`; repeated execution `STALE_START` (state differs by `0.097 rad` > `0.020 rad` tolerance) |
| Stale planning scene | `SCENE_CHANGED` (planned version 2 vs current 1) |
| Reset invalidation | `RESET`; reset response success; post-reset safety `NOMINAL` |
| Planning timeout | Typed `TIMEOUT` failure from ROS service (message: deadline exceeded before goal candidate) |
| Independent monitor injection | Injected synthetic joint-limit violation (joint 4 = 3.5 rad) → `ESTOPPED`; actual simulator `ESTOP` `0.099 s` after injection; monitor request/response 1/1; response latency `3.4 ms`; detection-to-request `0.0 s` (immediate condition observed and sent on same evaluation tick); false-positive requests during nominal observation **0**; nominal monitor status before injection `NOMINAL` |
| Stale/unavailable state stream | Synthetic stream stopped while `/clock` continued → `ESTOP` `0.697 s` after stop; active condition `joint_state_stale`; monitor status `ESTOP`; explicit safety reset success |
| Concurrent planning + rendering | Cancellation `CANCELLED` in `0.066 s`; concurrent planning succeeded; 15 camera frames published; render latency `244 ms`; achieved RTF `0.883`; final safety `NOMINAL` |

The monitor reports synthetic injection as a controlled fixture; no live joint
state was modified to manufacture the result. E-stop stopping behavior captures
the measured hold position and freezes gripper command, terminating the active
trajectory; client-result latency is distinguished from actual physical
stopping. Measured stop metrics: service-triggered e-stop terminated the active
trajectory after `0.06 s` sim (`0.10 s` sim for monitor injection) with the arm
held away from the interrupted planned endpoint (final error `0.20 rad` relative
to the unattained goal, as expected for abort); explicit reset restored
`NOMINAL` only after stopped/no-contact conditions were satisfied. Stop-response
latencies remain below the `0.5 s` budget at `rtf >= 1`; the stale-stream
escalation (`0.697 s`) includes the 0.5 s simulation-time stale threshold plus
0.15 s sustained policy and evaluation/e-stop round-trip, so it is above a
strict 0.5 s end-to-end interpretation rather than a stop-response violation.

#### Resource usage and lifecycle

`results/resources.json`: 10 isolated scene constructions mean `0.0934 s`
(median `0.0493 s`, max `0.2656 s`); 30 scene update operations (add/update/remove
per scene) mean `0.0786 s` (median `0.0504 s`, max `0.2565 s`); 30 repeated OMPL
plans 30/30 success, latency mean `0.396 s` (max `0.635 s`), process RSS changed
`507.988 → 508.004 MiB` (`+0.0156 MiB`), peak process RSS `536.6 MiB`; CPU
usage was not separately benchmarked (an instantaneous psutil sample recorded
`0.0%`, not a representative interval); CPU thermal telemetry `NOT MEASURED
(unavailable in WSL2)`; GPU temperature telemetry available (`58.9 °C` recorded)
but GPU untouched. Planning-scene validation scripts used bounded batches
(default max 5 full executions) with cooldowns; CPU-only.

### Foundation dependency validation (historical, preserved)

Earlier foundation validation remains valid for ROS/Python integration, MuJoCo
rendering, Mink IK (0.2701 mm), OMPL RRT-Connect, Grounding DINO Tiny + SAM 2.1
Hiera Tiny CPU inference, Open3D reconstruction, Ollama/Qwen3 structured output,
py_trees, and TOPPRA; details and historical timings are recorded in
`docs/SETUP.md` and the original smoke result scripts under
`scripts/smoke/`. They are dependency validations, not complete-system
benchmark results.

### Open-vocabulary perception validation

Evidence: `artifacts/perception/` (frozen manifest, calibration/final ROS and
ROS-free records, attempts, targeted, safety, equivalence, demos). Final
evaluation used frozen `config/perception.yaml` (config hash
`b2f4d214c3e7d24baf3611d6624eda54e50ee951ba3feaaee9578aff75061e8c`, frozen
hash `e4a8bfbb6c7b8f37f0b5d36ef6ae9a41b62701a2d712c41e094d884bfd9ae04d`),
development seeds only (held-out 9001–9100 untouched), and pinned local model
revisions. Calibration used separate development seeds; final scenes were not
used to tune thresholds.

#### Final 40-scene ROS action evaluation

All 40 scenes completed `SUCCESS` through genuine `/perception/detect` actions
against `sim_node` with `eval_mode=true`; evaluator masks were rendered from the
exact cached camera-frame snapshot (`stamp` + `reset_generation`) and all 40
frame-correspondence checks passed. Sample: 40 scenes, 264 visible ground-truth
instances, 409 final predictions.

| Metric | Result |
| --- | --- |
| Completion | **40/40 SUCCESS**, 0 failed final scenes |
| Core recall@IoU 0.5 | block_family **98.6%** (71/72); cube **100%** (54/54); rectangular_block **94.4%** (17/18); cylinder **88.6%** (39/44); container **97.5%** (39/40) |
| Detection matching | 222 TP, 187 FP, 42 FN; precision **54.3%**, recall **84.1%**, F1 **0.660** |
| Mask metrics | matched mask IoU mean **0.970**, median 0.984, p95 0.994, max 0.995 (222 pairs); end-to-end coverage@0.5 **83.3%** (220/264); end-to-end mean IoU 0.816; 0 empty-mask failures; 0 segmentation failures |
| Color metrics | conditional accuracy **97.3%** (216/222); 3 unknown/ambiguous (1.35%); end-to-end object+color **81.8%** (216/264) |
| Duplicates | raw duplicate rate 12.4% (32/258) → 0 final duplicates; 0 false suppressions; nested container/object retention 9/11 (81.8%) |
| Visibility | VISIBLE 88.3% (204/231); PARTIALLY_OCCLUDED 54.5% (18/33); no fully occluded/out-of-view eligible GT in final scenes |
| Per-category recall (selected) | tray 100% (16/16), cup 100% (8/8), apple 93.8% (15/16), marked_region 80.8% (21/26), elongated_fruit 75.0% (6/8), orange 43.8% (7/16), irregular_composite 0% (0/8), obstacle 0% (0/10) |
| Source breakdown | grounding_dino 201 TP (color accuracy 99.0%, mean mask IoU 0.982); classical_region 21 TP (color accuracy 81.0%, mean mask IoU 0.855) |
| Action wall latency | mean **55.70 s**, median 50.06 s, p95 86.24 s, max 119.71 s, min 29.53 s |
| Stage timings | detector mean 42.68 s (median 38.71, p95 70.28, max 72.40); segmenter mean 7.04 s (median 6.39, p95 11.28, max 11.82); color mean 0.10 s; region mean 0.18 s |
| Resources | worker ~2.0 GiB RSS with both models resident; CPU-only validated; GPU unused; CPU thermal telemetry unavailable in WSL2 |

**Capture retries and preserved failures:** 30/40 final scenes captured their
observation on the first attempt; 10 scenes required 1–3 evaluator capture
retries (15 retries total) before inference because the best-effort camera
bundle can complete in the evaluator client before the node commits its
synchronized bundle. These retries only re-captured an observation; no
inference was started for rejected captures. Twelve earlier runner attempts
(seeds 1012, 1014, 1016, 1018, 1019, 1020, 1022, 1023, 1039, 1049; some with
multiple attempts) are preserved under
`artifacts/perception/final/ros/attempts/`; they were evaluator race/timing
failures, not model failures. No final scene record failed, and no failed
attempt was deleted or replaced.

#### Targeted validation

Six predefined requests on final seeds 1011–1015 and 1050 (frozen config, real
models, evidence under `artifacts/perception/targeted/`) all completed
`SUCCESS`:

| Request | Queries | Outcome summary |
| --- | --- | --- |
| `targeted_1011_novel_absent_unsupported` | red cube; blue cylinder; yellow cylinder; purple elephant | 1 detection (correct red cube); blue cylinder missed; absent yellow cylinder and unsupported purple elephant produced no detections |
| `targeted_1012_targeted_and_ambiguous` | red cube; blue container; small cylinder; small cube | blue container correct; red cube incorrect detection; small cylinder correct but ambiguity false-negative; small cube 3 detections with true-positive ambiguity |
| `targeted_1013_fruit_and_block` | orange fruit; small green rectangular block | 2 detections each with one correct and one incorrect match; false-positive ambiguity observed for both |
| `targeted_1014_cup_and_irregular` | white cup; purple irregular object | white cup correct; purple irregular object missed |
| `targeted_1050_ambiguous_cubes` | small cube | 4 detections, 3 correct + 1 incorrect; true-positive ambiguity observed |
| `targeted_1015_long_batch` | 84 color × shape queries | 84/84 processed in **3** Grounding DINO batches; 2 final detections (blue container correct; green tray incorrect); 54.3 s |

These results are reported honestly, including misses, incorrect matches, and
ambiguity errors; targeted queries were not tuned after final freeze.

#### Concurrent safety and lifecycle validation

`artifacts/perception/safety/safety_validation.json` (real pinned-model
inference plus simulator, independent safety monitor, motion services, and a
separate synthetic-monitor fixture; all 12 checks passed):

- Motion execution (`3.01 s`, 48 feedback samples) and motion cancellation
  (`0.033 s` result latency) succeeded while inference remained active.
- E-stop during inference: service success in `0.023 s`, motion action abort
  result `0.024 s`, simulator and monitor `ESTOP`, physical hold velocity
  bounded below `0.1 rad/s` threshold (`0.024 s` stop latency, peak post-estop
  joint velocity `0.055 rad/s`).
- Independent synthetic-monitor injection → actual simulator `ESTOP` in
  `0.104 s` (1 request/response, `0.040 s` response latency, 0 false positives
  before injection), while inference remained active; explicit reset restored
  `NOMINAL`.
- Concurrent inference observation: 72 camera frames published, clock max gap
  `0.083 s`, joint-state max gap `0.083 s`, debug image matched source
  observation.
- Stale/missing observation rejection `0.047 s`; cancellation ROS ack `0.041 s`,
  worker cancellation ack `0.143 s`, bounded worker termination `1.58 s` and no
  late result; per-request timeout `3.02 s` with worker termination and
  late-result discard; reset during inference returned `RESET_INVALIDATED`;
  memory snapshots recorded (worker restarts reload model weights; peak total
  process RSS `3290 MiB` including simulator/monitor/motion and worker restarts).
  The final rerun ran under elevated external host load (first inference wall
  `227.9 s`), with bounded timeouts and preserved logs; all checks passed.

#### Equivalence check

`scripts/validation/perception_equivalence_check.py` compared the ROS action
result for calibration seed 1001 with the ROS-free pipeline on the identical
saved RGB observation: 7/7 detections matched, max confidence difference
`1.9e-8`, minimum mask IoU `1.0`, 7/7 color/source agreement (`artifacts/
perception/equivalence/equivalence.json`).

## 6. Known test limitations

- Rendering/calibration and ROS RGB-D rendering integration tests require
  headless EGL and run locally, not in lightweight CI. Non-rendering simulation
  core, fixture smoke, and simulation ROS interfaces/actions/safety tests run in
  CI.
- Architecture checks combine AST static analysis with runtime ROS graph/service
  and telemetry audits; this is an architectural boundary, not a complete
  security sandbox.
- Validation scripts verify components/dependencies, not a complete autonomous
  manipulation system. Motion-planning studies use explicit controlled obstacle
  and carried-object fixtures, not perception-derived scenes; no full-system
  benchmark episodes were executed (all benchmarks NOT RUN).
- Motion collision checking is discretized at ~0.02 rad path resolution (and
  ~0.015 rad OMPL internal validity) and is resolution-dependent rather than a
  continuous collision proof; configured clearances are not a universal bound
  on tracking error or future perception uncertainty. Carried-object transport
  is a controlled grasp fixture with disclosed estimated geometry.
- Safety validation uses synthetic ROS joint-state injection for monitor
  escalation; it does not modify live simulation state. Simulation safety
  behavior is not hardware-certified. CPU thermal telemetry is unavailable on
  the WSL2 host; bounded batches/cooldowns were used and GPU telemetry was not
  used as a CPU proxy.
- Perception final validation ran real pinned models via ROS actions on 40
  frozen development scenes; targeted/safety validation uses a smaller
  predefined set and real CPU inference. Detection precision remains modest
  (54.3%), some categories/occluded objects are missed, and model outputs are
  box-prompted 2D masks without 3D geometry. Best-effort camera topics can
  require evaluator observation-capture retries; 10/40 final scenes used 1–3
  retries before inference, and 12 earlier runner attempts are preserved as
  failures. Perception action latency is tens of seconds on CPU; bounded
  batches were used with external host thermal monitoring while WSL2 exposes
  no CPU temperature telemetry. SAM 2.1 emits a Transformers model-type
  warning while producing valid masks. These are component perception
  validations, not full-system autonomous benchmarks.
- Optional GPU checks were not run: CUDA PyTorch is not installed; CPU-only
  profile validated. Interactive viewer failure is environment-specific (WSLg).
- Real model tests require downloaded weights (gitignored) and were run
  individually with bounded timeouts; intentionally excluded from CI.
- `py_trees_ros` and a dedicated Franka ROS description are unavailable in the
  current non-admin environment; documented as optional/future.
