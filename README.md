# embodied_agent

**Training-Free Language-Guided Autonomous Robotic Manipulation and Planning
Framework Using MuJoCo, ROS 2 Jazzy, and Pretrained Foundation Models.**

[![CI](https://github.com/KuNaL8103/embodied_agent/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/KuNaL8103/embodied_agent/actions/workflows/ci.yml)

[Repository](https://github.com/KuNaL8103/embodied_agent) ·
[Architecture](docs/ARCHITECTURE.md) ·
[Setup](docs/SETUP.md) ·
[Interfaces](docs/INTERFACES.md) ·
[Testing](docs/TESTING.md) ·
[Benchmarks](docs/BENCHMARKS.md) ·
[Roadmap](docs/ROADMAP.md) ·
[Changelog](docs/CHANGELOG.md) ·
[Troubleshooting](docs/TROUBLESHOOTING.md)

> **Project status:** validated simulation and ROS 2 integration foundation.
> The repository implements a MuJoCo Franka Panda tabletop simulation owned by
> `sim_node`, deterministic seeded scenario generation, calibrated RGB-D camera
> publishing, TF2, feedback-based joint-trajectory and gripper action servers,
> contact monitoring, safety latching/reset, and an isolated evaluation
> boundary. The broader autonomous perception → scene graph → LLM planning →
> skill execution pipeline is **not yet implemented**; benchmark results remain
> **NOT RUN**.

## Project overview

`embodied_agent` is a local-first robotics software project targeting
training-free, natural-language-guided manipulation with a Franka Panda arm in
MuJoCo. The target system interprets an instruction, observes the scene through
event-driven RGB-D perception, builds a structured spatial scene graph, produces
a schema-validated symbolic plan using a local language model, and executes
reusable manipulation skills through deterministic motion planning, inverse
kinematics, and simulation.

The project is designed around CPU-only reproducibility, optional local GPU
acceleration under explicit resource profiles, strict separation between
privileged simulator state and autonomous components, and direct integration of
MuJoCo, Mink, OMPL, and TOPPRA rather than heavyweight middleware stacks.
Pretrained foundation models are used exclusively; no reinforcement learning,
imitation learning, fine-tuning, neural-network training, or training-dataset
collection is part of the design.

## Motivation

- **Training-free and local-first:** use pretrained foundation models and a
  local LLM on CPU by default, with no paid APIs or mandatory cloud dependency.
- **Reproducible robotics stack:** target Ubuntu 24.04 LTS, ROS 2 Jazzy, and
  Python 3.12 with pinned dependencies and audited environment scripts.
- **Safe and inspectable autonomy:** language-model outputs are symbolic JSON
  validated against schemas and deterministic semantics; the model never emits
  executable code, shell commands, raw actuator commands, or joint trajectories.
- **Honest simulation:** no live-scene weld constraints, object teleportation, or
  privileged ground-truth leakage into autonomous perception, planning, or
  execution. A separate evaluator boundary is reserved for explicit evaluation.
- **Minimal architecture:** direct MuJoCo physics, Mink inverse kinematics, OMPL
  motion planning, and one selected trajectory-timing dependency (TOPPRA).

## System architecture

The target architecture separates simulation, perception, scene understanding,
planning, skill execution, the behavior-tree executive, local LLM planning, and
independent evaluation into dedicated ROS 2 packages and nodes:

```mermaid
flowchart TB
    NL[Natural-language instruction] --> LLM[Local LLM symbolic planner]
    LLM --> VAL[Deterministic schema and semantic validation]
    VAL --> BT[Behavior-tree executive]
    BT --> SK[Reusable manipulation skills]
    BT --> PER[Event-driven perception workers]
    PER --> SG[Structured spatial scene graph]
    SG --> BT
    SG --> PLAN[Mink IK + OMPL + TOPPRA]
    PLAN --> SIM[sim_node: MuJoCo Franka Panda / ROS 2 Jazzy]
    SIM --> BT
    SIM -. eval_mode only .-> EVAL[Independent evaluator]
```

Design decisions D1–D12 cover single live actuator ownership, simulation time,
event-driven perception, an isolated planning model, reusable skills,
deterministic ambiguity handling, privileged-state isolation, reactive behavior
trees, spatial/RGB-D conventions, inference isolation, and minimal dependencies.
See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and
[docs/INTERFACES.md](docs/INTERFACES.md).

## Current capabilities

### MuJoCo simulation and ROS 2 integration

- **`sim_node` single live actuator owner:** the pinned MuJoCo Menagerie Franka
  Emika Panda (`c78175e250ba36b0c131b8886bdce64eb77bb22a`, Apache-2.0) with
  parallel-jaw gripper is loaded into a procedural tabletop scene. Physics runs
  at the verified 0.002 s timestep with a 0.01 s control period (5 substeps).
  Only `sim_node`'s designated writer touches live `data.ctrl`; all motion uses
  real position actuators through feedback controllers.
- **Verified robot model and mappings:** arm joints `joint1`–`joint7` map to
  ROS joints `panda_joint1`–`panda_joint7`; finger joints `finger_joint1/2`
  map to `panda_finger_joint1/2`; actuators `actuator1`–`actuator7` drive the
  arm and `actuator8` drives the coupled `split` tendon. The TCP frame
  `panda_hand_tcp` (offset `0 0 0.1034 m` in `panda_hand`) is aligned with the
  fingertip-pad geometry. Physical Franka limits and simulation-specific
  controller settings are stored separately in `config/robot.yaml`.
- **Procedural tabletop object library:** cubes, rectangular blocks, cylinders,
  apple/orange-like spheres, elongated capsule fruit, open-top hollow cups,
  irregular composite objects, open-top containers, low-wall trays, static
  obstacles, and collision-free visual target regions with documented
  dimensions, density, friction, and solver settings in `config/objects.yaml`.
- **Deterministic seeded scenario generation:** NumPy PCG64 generates
  non-overlapping, workspace-constrained scenes for `basic_pick_place`,
  `spatial_placement`, `sorting`, `stacking`, `pushing`, `obstacle_scene`,
  `cluttered_scene`, `object_library_showcase`, `camera_calibration`, and the
  two isolated grasp-validation scenarios. Canonical scenario/config hashing,
  bounded rejection sampling with clear failure diagnostics, and randomized
  camera/lighting options are implemented.
- **Deterministic reset and reset epochs:** scenario reset cancels active goals,
  restores robot and object initial states, clears controller state, increments
  a reset generation, and preserves a latched emergency stop until explicit
  safety reset. Node simulation time remains globally monotonic across resets;
  standalone `SimWorld` deterministic resets can restart time at zero.
- **ROS 2 interfaces:** `/clock`, `/joint_states` (9 joints, best-effort),
  `/tf`, `/tf_static`, `/diagnostics`, `/safety/status` (reliable,
  transient-local), RGB `rgb8` and depth `32FC1` meter image streams plus
  color/depth `CameraInfo`, `/arm_controller/follow_joint_trajectory`
  (`control_msgs/FollowJointTrajectory`),
  `/gripper_controller/gripper_cmd` (`control_msgs/GripperCommand`),
  `/sim/reset_scenario`, `/safety/trigger_estop`, `/safety/reset`, and the
  eval-mode-only `/sim_eval/get_ground_truth` service.
- **Verified TF2 hierarchy:** `world` → `table`, `panda_link0` → … →
  `panda_link7` → `panda_hand` → `panda_hand_tcp` plus finger frames, and
  `world` → `camera_link` → `camera_color_optical_frame`. Static transforms are
  used only for genuinely static relationships; camera extrinsics use dynamic
  TF because scenario resets may randomize the camera. Movable-object frames are
  never published.
- **Feedback-based arm trajectory controller:** validates joint names,
  dimensions, finite values, timestamps, start state, joint limits, and
  velocity/acceleration bounds under the documented zero-velocity smoothstep
  interpolation policy; publishes desired/actual/error feedback; monitors path
  and goal tolerances with measured physical tracking; supports cancellation and
  standard error codes (`INVALID_JOINTS`, `INVALID_GOAL`,
  `OLD_HEADER_TIMESTAMP`, `PATH_TOLERANCE_VIOLATED`,
  `GOAL_TOLERANCE_VIOLATED`). Concurrent arm goals are rejected deterministically.
- **Parallel-jaw gripper controller:** public position is the total finger
  displacement (`finger_joint1 + finger_joint2`, `[0.0, 0.08] m`); the physical
  inner pad gap equals width + `0.003 m`. Supports open/close/intermediate
  targets, reached/stalled/timeout distinction, actual position/effort feedback,
  force-limited commands via `max_effort` (bounded by the simulated tendon
  actuator force law), cancellation, and e-stop holding.
- **Contact monitoring and safety:** contact classifier distinguishes robot
  self-contact, robot–table, robot–static environment, robot–object,
  gripper–object (permitted intentional interaction), object–support, and
  object–object contacts. Fault classes downgrade safety to `DEGRADED`;
  emergency stop latches `ESTOP`, interrupts active goals, holds the arm at its
  measured position and freezes gripper command, rejects incompatible goals,
  and requires explicit `/safety/reset` while stopped. Autonomy-facing safety
  messages use anonymized contact categories only.
- **Privileged evaluation boundary:** `embodied_sim.privileged` and the
  `/sim_eval/get_ground_truth` service exist only when `eval_mode=true`
  (default false). Autonomous packages are statically forbidden from importing
  privileged modules or `/sim_eval` interfaces. `embodied_eval` provides
  canonical hashing, a versioned JSONL trace schema, interruption-safe evidence
  recording, and an evaluator-side ground-truth service client.
- **Calibrated RGB-D camera:** fixed external camera configured in
  `config/cameras.yaml` (640×480, `fovy=45°`, 1 Hz default). Intrinsics
  `fx=fy=579.4113`, `cx=319.5`, `cy=239.5` follow pixel-center convention;
  MuJoCo depth is already metric z-depth in meters along the camera axis and is
  published as `32FC1` without a second nonlinear conversion. Background and
  out-of-range pixels are zero (invalid); optional noise/dropout defaults to
  disabled. A dedicated rendering worker thread uses an isolated mirror
  `MjData`, immutable snapshots, latest-frame-only bounded scheduling, and
  reset-generation dropping so physics and safety callbacks never wait on
  rendering.
- **Controlled contact-physics validation fixture:** an isolated privileged
  fixture uses known object poses, test-only Mink numerical IK, and the real
  gripper/trajectory controllers to lift cubes and cylinders through genuine
  MuJoCo contact physics. This fixture is **not** autonomous perception-guided
  manipulation and is not imported by runtime packages.

### Validated environment and ROS workspace

- **Environment audit and reproducible setup:** `scripts/audit_env.sh`,
  `scripts/setup_env.sh`, `scripts/env.sh`, pinned requirements, and a verified
  ROS 2 Jazzy + Python 3.12 virtual-environment bridge (`PYTHONNOUSERSITE=1`,
  venv site-packages exposed through `PYTHONPATH`, localhost discovery).
- **ROS 2 workspace:** 10 buildable ROS 2 packages under `src/`, including
  `embodied_interfaces` (`ament_cmake` + `rosidl`) with 6 custom messages, 8
  services, and 5 actions compiled and testable through `colcon`.
- **Diagnostic ROS node:** `embodied_bringup.env_probe` proves venv-only
  dependency discovery, ROS 2 publisher/subscriber communication, and clean
  shutdown.
- **Architecture boundary enforcement:** AST checks and isolated fixtures
  prevent autonomous packages from referencing privileged simulator/evaluator
  state, verify single live actuator ownership, gate privileged imports, and
  keep the physics-validation fixture out of runtime packages.
- **Benchmark architecture:** disjoint deterministic development/held-out seeds,
  smoke/standard/extended episode profiles, 11 instruction families, metric
  definitions, and planned ablations. **No benchmark episodes have been
  executed; all benchmark results are NOT RUN.**
- **Dependency and functional validation:** genuine CPU-only checks for ROS 2
  integration, MuJoCo + Franka Panda simulation and offscreen RGB-D rendering,
  Mink IK, OMPL RRT-Connect, Grounding DINO Tiny + SAM 2.1 Hiera Tiny inference,
  Open3D RGB-D reconstruction, local Ollama/Qwen3 structured output, py_trees
  behavior trees, and TOPPRA time parameterization.

**Not yet implemented:** motion-planning and safety services from
`embodied_motion`, perception workers (`embodied_perception`), scene graph node
(`embodied_scene`), autonomous manipulation skills (`embodied_skills`), local
LLM planner node (`embodied_task_planning`), behavior-tree executive
(`embodied_executive`), full evaluation runner/node, and full-system benchmark
execution. The system cannot yet autonomously perceive objects or manipulate
them from a natural-language instruction.

## Technology stack

| Area | Validated choice | Version / revision |
| --- | --- | --- |
| OS / middleware | Ubuntu 24.04 LTS, ROS 2 Jazzy, Python 3.12 | Python 3.12.3 |
| Physics simulator | MuJoCo | 4.0.1 |
| Robot model | MuJoCo Menagerie Franka Emika Panda (Apache-2.0) | commit `c78175e250ba36b0c131b8886bdce64eb77bb22a` |
| ROS interfaces | `rclpy`, `control_msgs`, `sensor_msgs`, `tf2_ros`, `diagnostic_msgs`, `rosgraph_msgs` | ROS 2 Jazzy packages |
| Kinematics | Mink with `daqp` solver backend | 1.4.0 |
| Motion planning | OMPL (official wheel, RRT-Connect) | 2.0.3 |
| Trajectory timing | TOPPRA (selected; Ruckig evaluated) | 0.6.11 |
| Open-vocabulary detection | Grounding DINO Tiny via Transformers | revision `a2bb814dd30d776dcf7e30523b00659f4f141c71` |
| Instance segmentation | SAM 2.1 Hiera Tiny via Transformers | revision `de431c4043854a71d8101e17995dfe596bf101a5` |
| ML runtime | PyTorch CPU + TorchVision CPU | 2.6.0+cpu / 0.21.0+cpu |
| 3D geometry | Open3D CPU (headless) | 0.20.0 |
| Local LLM | Ollama + Qwen3 compact model | Ollama 0.40.22; `qwen3:1.7b` (Qwen3-4B tags verified) |
| Schemas | Pydantic v2 | 2.14.4 |
| Behavior trees | py_trees (`py_trees_ros` requires admin apt install) | 2.6.0 |
| Numerics / imaging | NumPy (apt ABI baseline), SciPy, OpenCV headless, Pillow | 1.26.4 / 1.12.0 / 4.11.0.86 / 10.2.0 |
| Engineering | colcon, pytest, Ruff, GitHub Actions | pytest 8.4.2, Ruff 0.17.7 |

Detailed dependency sources, licensing, and compatibility notes are documented in
[docs/SETUP.md](docs/SETUP.md).

## Repository structure

```text
embodied_agent/
├── .github/workflows/ci.yml        # CPU CI on ros:jazzy-ros-base
├── .gitignore
├── LICENSE                         # Apache-2.0
├── README.md
├── pyproject.toml                  # Ruff and pytest configuration
├── requirements/                   # pinned runtime, CPU/CUDA torch, dev, constraints
├── config/
│   ├── robot.yaml, simulation.yaml, cameras.yaml, objects.yaml, validation.yaml
│   ├── perception.yaml
│   ├── profiles/{cpu_only,gpu_split,gpu_full}.yaml
│   └── scenarios/                  # development, showcase, calibration, validation scenes
├── scripts/
│   ├── audit_env.sh, setup_env.sh, env.sh
│   ├── fetch_assets.sh, download_models.sh, run_tests.sh
│   ├── validate_grasp_physics.py   # resumable controlled contact-physics runner
│   ├── measure_sim_performance.py  # simulation/rendering/controller measurements
│   ├── generate_simulation_demos.py
│   └── smoke/                      # dependency validation scripts + scene fixture
├── src/
│   ├── embodied_interfaces/        # ament_cmake + rosidl (6 msg / 8 srv / 5 action)
│   ├── embodied_sim/               # implemented simulation core + ROS sim_node
│   ├── embodied_motion/            # scaffold: motion planning planned
│   ├── embodied_perception/        # scaffold: perception integration planned
│   ├── embodied_scene/             # scaffold: scene understanding planned
│   ├── embodied_skills/            # scaffold: manipulation skills planned
│   ├── embodied_task_planning/     # scaffold: local LLM planning planned
│   ├── embodied_executive/         # scaffold: behavior-tree executive planned
│   ├── embodied_bringup/           # sim.launch.py, RViz config, env_probe diagnostic
│   └── embodied_eval/              # hashing, trace recorder, evaluator client
├── tests/                          # unit, architecture, integration, sim, render suites
├── benchmarks/                     # splits, profiles, instruction families (NOT RUN)
├── docs/                           # architecture, setup, interfaces, testing, etc.
│   └── media/                      # genuine simulation and validation media
└── assets/                         # asset documentation; downloads are gitignored
```

## Installation

**Prerequisites:** Ubuntu 24.04 LTS, ROS 2 Jazzy with `colcon` and `rosdep`,
Python 3.12, `git`, `cmake`, `build-essential`, and `curl`. See
[docs/SETUP.md](docs/SETUP.md) for the complete audited environment and
system-specific notes.

```bash
git clone https://github.com/KuNaL8103/embodied_agent.git
cd embodied_agent
git checkout main

# Create the isolated project environment (CPU-only default; no sudo pip)
./scripts/setup_env.sh

# Source ROS 2 Jazzy, activate .venv, and configure local discovery/module paths
source scripts/env.sh

# Fetch pinned external assets and foundation-model snapshots (gitignored)
./scripts/fetch_assets.sh
./scripts/download_models.sh
```

- `setup_env.sh` defaults to CPU-only PyTorch (`requirements/torch-cpu.txt`) and
  supports `--torch cu124` for optional CUDA wheels; GPU execution is not yet
  validated. It never installs packages globally or requires `sudo pip`.
- If `ensurepip` is unavailable, `setup_env.sh` bootstraps pip inside `.venv`
  using the official `get-pip.py` script.
- Local Ollama installation without sudo, model retrieval, and Qwen3-4B tag
  verification are documented in [docs/SETUP.md](docs/SETUP.md).

## Build and simulation usage

```bash
source scripts/env.sh
colcon build --symlink-install
```

The workspace root is a colcon workspace. The build compiles all 10 packages,
including custom interfaces generated with `rosidl`, and installs configuration
and launch resources into package share directories.

Launch the real headless tabletop simulation with a development seed:

```bash
source scripts/env.sh

ros2 launch embodied_bringup sim.launch.py \
    scenario:=basic_pick_place \
    seed:=1001 \
    headless:=true \
    viewer:=false \
    eval_mode:=false
```

Optional launch arguments: `rtf` (default `1.0`), `camera_rate` (Hz,
`0.0` disables rendering), `camera_width` / `camera_height` (default
`640`/`480`), `eval_mode` (`false` by default), and `rviz` (`false` by
default; provides TF and camera image displays without requiring an unavailable
robot-description package). Interactive MuJoCo GLFW visualization is unavailable
in the validated WSLg environment; headless EGL RGB-D rendering is the verified
path, and `viewer:=true` logs a warning while continuing headless.

Useful verification commands while the simulation is running:

```bash
ros2 topic list
ros2 service list
ros2 topic hz /clock
ros2 topic echo --once /joint_states
ros2 action list
ros2 service call /safety/trigger_estop embodied_interfaces/srv/TriggerEstop "{reason: 'demonstration'}"
ros2 service call /safety/reset embodied_interfaces/srv/ResetSafety "{reason: 'demonstration reset'}"
```

With `eval_mode:=true`, the privileged `/sim_eval/get_ground_truth` service is
created; with the default `eval_mode:=false` it does not exist. Scenario reset
is available through `/sim/reset_scenario`. See
[docs/INTERFACES.md](docs/INTERFACES.md) for exact topic, action, service, QoS,
and error-code semantics.

## Testing and validation

```bash
source scripts/env.sh

ruff check .
ruff format --check .
pytest -m unit tests
pytest -m architecture tests/architecture
pytest -m "sim and not render" tests
pytest -m render tests
pytest -m "integration and not render" tests
pytest -m integration tests

colcon build --symlink-install
colcon test
colcon test-result --verbose

./scripts/run_tests.sh --tier unit
./scripts/run_tests.sh --tier integration
./scripts/run_tests.sh --tier sim
./scripts/run_tests.sh --tier models
```

Test markers include `unit`, `integration`, `sim`, `render`, `models`, `gpu`,
`slow`, `mock`, and `architecture`. Rendering tests require a headless EGL
runtime and are run locally (not in lightweight CI). Foundation-model and
local-LLM validation scripts require downloaded model weights or a local Ollama
service and remain outside the lightweight CI path; GPU tests remain opt-in.

Validation evidence is written under the gitignored `artifacts/` directory,
including `artifacts/simulation/measurements/`,
`artifacts/simulation/demos/`, and
`artifacts/simulation/grasp_validation/`. Detailed test categories, commands,
CI coverage, and measured results are in [docs/TESTING.md](docs/TESTING.md).

### Test results

| Check | Result |
| --- | --- |
| `ruff check .` / `ruff format --check .` | PASS |
| Unit tests (`pytest -m unit tests`) | **130 passed** |
| Architecture boundary tests (`pytest -m architecture tests/architecture`) | **15 passed** |
| Headless simulation-core tests (`pytest -m "sim and not render" tests`) | **12 passed** |
| RGB-D calibration/rendering tests (`pytest -m render tests`) | **7 passed** (local EGL) |
| Full simulation tests (`pytest -m sim tests`) | **17 passed** (local EGL) |
| ROS integration tests (`pytest -m "integration and not render" tests`) | **9 passed** |
| Full ROS integration tests (`pytest -m integration tests`) | **11 passed** (local EGL for 2 render tests) |
| `colcon build --symlink-install` | PASS — 10 packages |
| `colcon test` / `colcon test-result --verbose` | PASS — 22 tests, 0 failures/errors |

Exact counts for the final validation run are recorded in
[docs/TESTING.md](docs/TESTING.md); test suites overlap (for example,
architecture tests are also marked unit), so totals are reported per selection
rather than summed.

## Calibration and contact-physics validation

### RGB-D calibration

The configured 640×480 camera (`fov=45°`) has `fx=fy=579.4113`,
`cx=319.5`, `cy=239.5`. Against the actual rendered metric depth of a known
calibration board plane at `z=0.29 m`:

- max analytical calibration error: `2.1e-13 mm` (exact configured geometry/TF
  model; on the order of floating-point precision);
- max rendered depth error at pixel centers: `0.00012 mm`;
- max pixel quantization error: `1.504 mm`;
- max total noise-free back-projection error: **`1.504 mm`** (target ≤ 2 mm);
- RGB–depth alignment: all 1716 sampled colored-marker pixels back-project
  inside the known 6×6×5 cm marker box bounds.

Depth semantics were verified as metric z-depth along the camera axis in
meters; MuJoCo already returns metric depth and no second depth-buffer
conversion is applied. See `artifacts/simulation/measurements/camera_calibration.json`
for per-sample evidence.

### Controlled contact-physics validation

The isolated privileged fixture validates real simulated gripper contact with
frozen thresholds before final runs:

- minimum actual lift height ≥ `0.10 m` (commanded lift `0.15 m`);
- hold duration `1.0 s` simulation time;
- object-to-gripper relative displacement change ≤ `0.02 m`;
- gripper–object contact evidence ≥ 1 contact and summed normal force ≥ `0.5 N`;
- no safety faults (`NOMINAL` throughout), successful controller goals, final
  arm tracking error ≤ `0.03 rad`, and safe post-episode reset.

Calibration (direct controller-level fixture, development seeds 1001–1005):
cube **5/5**, cylinder **5/5**. After freezing thresholds and configuration,
final validation ran through **genuine ROS 2 actions/services** against the
launched `sim_node`:

| Category | Seeds | Attempts | Successes | Success rate | Actual lift range | Max relative displacement | Max final arm error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Cube | 1021–1040 | 20 | 20 | **100%** | 0.1496–0.1506 m | 0.0008 m | 0.019 rad |
| Cylinder | 1041–1060 | 20 | 20 | **100%** | 0.1468–0.1485 m | 0.0032 m | 0.018 rad |

All 40 final episodes recorded nominal safety, gripper–object contact forces
around 2.48–2.50 N summed over contact points, stalled gripper closure widths
of ~0.050 m (cube) and ~0.0496 m (cylinder), and successful resets. No
artificial welds, object attachments, teleportation, direct object-pose writes,
or privileged services were used for autonomous execution; the fixture is
explicitly disclosed as controlled ground-truth validation, not autonomous
perception-guided manipulation. Per-episode evidence is preserved under
`artifacts/simulation/grasp_validation/final/` and calibration/exploratory
attempts under `artifacts/simulation/grasp_validation/calibration/`.

## Performance measurements

Measured locally on the audited WSL2 host (CPU-only physics and Mesa `llvmpipe`
software rendering; CPU thermal telemetry unavailable; GPU compute unused).
These are simulation-component measurements, **not** full-system benchmark
results. Evidence: `artifacts/simulation/measurements/simulation_performance.json`.

| Measurement | Measured value |
| --- | --- |
| Physics timestep | 0.002 s |
| Control period (simulation time) | 0.01 s (100 Hz simulation-time control) |
| Direct physics stepping (no rendering) | ~7,800–10,900 physics steps/s; 15.6–21.8× unthrottled real-time factor |
| Live ROS node wall control frequency (rtf=1) | 99.48 Hz (camera off), 99.35 Hz (1 Hz RGB-D) |
| Real-time factor achieved (rtf=1, 6 s window incl. worker startup) | 1.000 (camera off), 0.974 (1 Hz 640×480), 0.963 (2 Hz 320×240) |
| Control-loop jitter mean / max | 0.03 / 0.26 ms (camera off); 0.25 / 4.25 ms (1 Hz 640×480); 0.30 / 4.57 ms (2 Hz 320×240) |
| Offscreen RGB render 640×480 (8 frames, warm) | 151.98 ms mean (124.3–203.4 ms) |
| Offscreen depth render 640×480 | 16.86 ms mean (12.1–23.8 ms) |
| Combined RGB-D render 640×480 | 170.92 ms mean (140.2–227.2 ms) |
| Achieved camera publication rate | 1.00 Hz at 640×480 / 1 Hz requested; 1.98 Hz at 320×240 / 2 Hz requested; 0 render failures, 0 queue backlog |
| Observation age at 1 Hz 640×480 | 0.20 s sim / 0.204 s wall (mean latest diagnostic) |
| E-stop latency (service request to aborted goal result) | 12.7–14.0 ms (camera active); 12.8 ms (camera off) |
| Cancellation latency (client cancel request to canceled result) | 19.4–20.2 ms (camera active); 15.1 ms (camera off) |
| Trajectory execution (ROS action, 2.5 s move) | RMSE 0.00233 rad; max error 0.00558 rad; final error 0.00482 rad; 2.49 s sim / 2.52 s wall; succeeded |
| Empty gripper close (0.08→0.0 m) | 0.35 s sim; final width 0.0027 m; width error 0.0027 m; reached goal |
| Intermediate gripper target 0.04 m | 0.28 s sim; final width 0.0373 m; width error 0.0027 m; reached goal |
| Cube contact stall | width 0.04995 m; effort ~2.50 N; stalled=true, reached_goal=false |
| `sim_node` CPU / RSS samples | 21–139% of one core depending on rendering; 414–633 MiB RSS |
| Direct simulation process peak RSS | ~324 MiB |
| CPU temperature telemetry | Unavailable on audited host (recorded; not equated with safety) |

CPU-only software rendering makes 640×480 RGB-D a roughly 5–6 Hz upper-bound
task; the documented conservative default camera rate is **1 Hz**, with
2 Hz verified at 320×240. Larger rates/resolutions remain configurable but are
not validated as sustained real-time streams on this CPU-only host.

## Demonstrations

### Simulation scenes and calibration

![Randomized tabletop scenes](docs/media/randomized_tabletop_scenes.png)
*Genuine offscreen renders from eight distinct development seeds across
procedural scenarios (`basic_pick_place`, `sorting`, `stacking`, `pushing`,
`obstacle_scene`, `cluttered_scene`, `object_library_showcase`,
`spatial_placement`), each stamped with scenario name, seed, and scenario hash.*

![RGB and metric depth panel](docs/media/panda_rgb_depth.png)
*Actual configured 640×480 RGB and `32FC1` metric depth frames (meters) from
`sim_node`'s simulation environment with the Franka Panda and tabletop scene.*

### Trajectory execution

![ROS trajectory execution](docs/media/trajectory_execution.gif)
*Actual camera frames recorded while a real `FollowJointTrajectory` goal
executed through the ROS 2 action server (2.49 s simulation duration, goal
result `SUCCEEDED`, tracking RMSE 0.00233 rad, maximum error 0.00558 rad,
final error 0.00482 rad).*

### Controlled contact-physics validation

![Gripper contact validation](docs/media/gripper_contact_validation.gif)
*Controlled physics-validation fixture using real simulated gripper contact.
This is not autonomous perception-guided manipulation. The fixture uses known
object poses and test-only numerical IK to command the real controllers; the
object is lifted and held only through MuJoCo contact and friction.*

Additional foundation validation media from the pinned pretrained perception
models are preserved under `docs/media/` and documented in
[docs/media/README.md](docs/media/README.md).

## Current limitations

- **Autonomous pipeline not implemented:** perception, scene graph, autonomous
  grasp synthesis, collision-aware motion planning, local LLM planning,
  behavior-tree execution, and full evaluation/benchmark runner nodes are
  planned, not implemented. The repository cannot yet autonomously interpret
  instructions or manipulate objects.
- **Privileged-fixture physics validation:** grasp validation uses
  privileged object poses and test-only IK for a controlled cube/cylinder
  fixture; it is not autonomous perception-guided manipulation. Only a single
  target object is present in the validation scenarios, with yaw randomization
  bounded to ±20°.
- **CPU rendering throughput:** offscreen Mesa `llvmpipe` rendering takes
  ~170 ms mean per 640×480 RGB-D frame; conservative default camera rate is
  1 Hz (2 Hz verified at 320×240). Synchronous high-rate camera streams are not
  validated. A dedicated rendering worker with bounded latest-only scheduling
  keeps safety response in the tens of milliseconds, but CPU usage increases
  substantially while rendering.
- **Interactive viewer unavailable under WSLg:** the GLFW viewer probe timed
  out historically; headless EGL rendering is fully operational and documented.
  RViz is optional and displays TF/camera images without robot meshes because
  no dedicated `franka_description` package is available.
- **Controller scope:** interpolation is deterministic zero-velocity smoothstep
  with feedback PI correction; TOPPRA-based trajectory timing and collision-aware
  OMPL planning belong to the subsequent motion-planning integration. The
  controller does not yet provide torque/force control or hardware-certified
  safety; simulated safety is not hardware safety certification.
- **Contact monitoring scope:** initial classification covers major contact
  classes and fault policies; the independent motion safety monitor will be
  extended later. Contact force thresholds are simulation-specific.
- **Privileged boundary scope:** the evaluator boundary is an architectural
  data-access boundary (static AST checks plus runtime ROS graph/service and
  telemetry audits), not a complete security sandbox.
- **Benchmarks not executed:** all benchmark profiles and metrics are defined,
  but no benchmark episodes have been run. Contact-physics validation and
  component measurements are not benchmark results.
- **GPU execution not validated:** CUDA PyTorch wheels are specified but only the
  CPU-only profile has been validated. CPU thermal telemetry is unavailable on
  the audited host.
- **Library notes:** `py_trees_ros` requires an admin apt installation; OMPL
  2.0.3 emits nanobind leak diagnostics at shutdown with exit code 0; SAM 2.1
  emits a model-type warning through Transformers while producing valid masks.

## Planned capabilities

The feature-based technical roadmap is maintained in
[docs/ROADMAP.md](docs/ROADMAP.md). Planned capabilities, none yet implemented:

- **Kinematics, collision-aware motion planning, and safety monitoring:** Mink
  IK service, isolated MuJoCo planning model, OMPL planning, TOPPRA trajectory
  timing, motion safety monitor, and extended fault handling.
- **Event-driven open-vocabulary perception:** isolated Grounding DINO Tiny and
  SAM 2.1 Hiera Tiny inference workers, inventory and targeted detection,
  on-demand debug images, and resource-profile-aware model lifecycle.
- **3D scene understanding and spatial reasoning:** RGB-D reconstruction, object
  localization/tracking, spatial relations under the robot-base convention, and
  structured scene graphs with visualization markers.
- **Reusable manipulation skills:** geometric grasp synthesis and parameterized
  reach, grasp, pick, place, push, stack, release, and retreat skills.
- **Local LLM symbolic planning and validation:** structured planning, query
  extraction, deterministic schema/semantic validation, ambiguity handling,
  plan repair, and model selection tuning.
- **Reactive behavior-tree executive and recovery:** cancellation, verification,
  bounded retries, targeted re-perception, alternative grasps, motion
  replanning, and safe termination.
- **Integrated evaluation and benchmarking:** evaluation node, experiment
  runner, metrics computation, and execution of the defined smoke/standard/
  extended benchmark profiles.
- **Release hardening and documentation:** reproducibility audit, packaging,
  final documentation, and stable release preparation.

## Licensing and attribution

Project source code is licensed under **Apache-2.0** (see [LICENSE](LICENSE)).
Third-party dependencies and pretrained models retain their own licenses; see
[docs/SETUP.md](docs/SETUP.md) for the dependency/license matrix and attribution
details. Key attributions:

- **MuJoCo Menagerie Franka Emika Panda model** (`google-deepmind/mujoco_menagerie`,
  commit `c78175e250ba36b0c131b8886bdce64eb77bb22a`), Apache-2.0. Assets are
  downloaded into the gitignored `assets/external/` directory with upstream
  license files retained; the model source files are not modified.
- **Franka Emika Panda datasheet / Franka Control Interface documentation** for
  physical joint position, velocity, acceleration, and effort limits.
- **Grounding DINO Tiny** (`IDEA-Research/grounding-dino-tiny`, revision
  `a2bb814dd30d776dcf7e30523b00659f4f141c71`), Apache-2.0.
- **SAM 2.1 Hiera Tiny** (`facebook/sam2.1-hiera-tiny`, revision
  `de431c4043854a71d8101e17995dfe596bf101a5`), Apache-2.0.
- **Qwen3** models (Apache-2.0) served locally via **Ollama** (MIT). Model
  weights are never committed to this repository.
- Other major dependencies include MuJoCo (Apache-2.0), Mink (Apache-2.0), OMPL
  (BSD-3-Clause), TOPPRA (MIT), Open3D CPU (MIT), PyTorch/TorchVision
  (BSD-3-Clause), Transformers (Apache-2.0), and ROS 2 Jazzy (Apache-2.0).
