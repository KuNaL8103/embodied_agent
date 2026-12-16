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

> **Project status:** validated foundation and dependency/technical validation
> (v0.1.0). The full autonomous manipulation pipeline is not yet implemented.
> Implemented capabilities are limited to the verified foundation, compiled
> interface definitions, configuration/validation tooling, architecture boundary
> checks, benchmark definitions, and dependency-level functional validation
> described below. Planned capabilities are clearly separated from verified work.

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
    PLAN --> SIM[MuJoCo Franka Panda simulation / ROS 2 Jazzy]
    SIM --> BT
    SIM -. eval_mode only .-> EVAL[Independent evaluator]
```

Design decisions D1–D12 cover single live actuator ownership, simulation time,
event-driven perception, an isolated planning model, reusable skills,
deterministic ambiguity handling, privileged-state isolation, reactive behavior
trees, spatial/RGB-D conventions, inference isolation, and minimal dependencies.
See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full decision log and
proposed interfaces in [docs/INTERFACES.md](docs/INTERFACES.md).

## Implemented capabilities

The following are implemented and verified in the current foundation release:

- **Environment audit and reproducible setup:** `scripts/audit_env.sh`,
  `scripts/setup_env.sh`, `scripts/env.sh`, pinned requirements, and a verified
  ROS 2 Jazzy + Python 3.12 virtual-environment bridge. `env.sh` exposes the
  project venv site-packages to colcon-generated scripts, hides user-site
  packages, selects localhost ROS discovery, and preserves the system NumPy
  1.26.4 ABI baseline.
- **ROS 2 workspace scaffolding:** 10 buildable ROS 2 packages under `src/`,
  including `embodied_interfaces` (`ament_cmake` + `rosidl`) with 6 custom
  messages, 8 services, and 5 actions compiled and testable through `colcon`.
- **Diagnostic ROS node:** `embodied_bringup.env_probe`, launched with
  `ros2 run`, proves venv-only dependency discovery, ROS 2 publisher/subscriber
  communication, and clean shutdown.
- **Configuration and resource profiles:** validated YAML configuration for the
  robot, simulation, perception, and `cpu_only` / `gpu_split` / `gpu_full`
  resource profiles.
- **Architecture boundary enforcement:** AST-based static checks and isolated
  positive/negative fixtures prevent autonomous packages from referencing
  privileged simulator/evaluator state or evaluation-only interfaces.
- **Benchmark architecture:** disjoint deterministic development/held-out seeds,
  smoke/standard/extended episode profiles, 11 instruction families, metric
  definitions, and planned ablation configurations. **No benchmark episodes have
  been executed; all benchmark results are NOT RUN.**
- **Dependency and functional validation:** genuine CPU-only checks for ROS 2
  integration, MuJoCo + Franka Panda simulation and offscreen RGB-D rendering,
  Mink IK, OMPL RRT-Connect, Grounding DINO Tiny + SAM 2.1 Hiera Tiny inference,
  Open3D RGB-D reconstruction, local Ollama/Qwen3 structured output, py_trees
  behavior trees, and TOPPRA trajectory time parameterization.
- **CI:** GitHub Actions workflow on `ros:jazzy-ros-base` running Ruff,
  unit/architecture tests, `colcon build`, `colcon test`, ROS integration tests,
  and lightweight CPU headless validation.

**Not yet implemented:** functional `sim_node`, motion/safety services,
perception/scene nodes, reachable manipulation skills, local planner node,
behavior-tree executive, evaluation node, full-system integration, and benchmark
execution. Package scaffolding and provisional interfaces exist, but the system
cannot yet autonomously manipulate objects.

## Technology stack

| Area | Validated choice | Version / revision |
| --- | --- | --- |
| OS / middleware | Ubuntu 24.04 LTS, ROS 2 Jazzy, Python 3.12 | Python 3.12.3 |
| Physics simulator | MuJoCo | 4.0.1 |
| Robot model | MuJoCo Menagerie Franka Emika Panda (Apache-2.0) | commit `c78175e250ba36b0c131b8886bdce64eb77bb22a` |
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
│   ├── robot.yaml, simulation.yaml, perception.yaml
│   └── profiles/{cpu_only,gpu_split,gpu_full}.yaml
├── scripts/
│   ├── audit_env.sh, setup_env.sh, env.sh
│   ├── fetch_assets.sh, download_models.sh, run_tests.sh
│   └── smoke/                      # dependency validation scripts + scene fixture
├── src/
│   ├── embodied_interfaces/        # ament_cmake + rosidl (6 msg / 8 srv / 5 action)
│   ├── embodied_sim/               # scaffold: simulation integration planned
│   ├── embodied_motion/            # scaffold: motion planning integration planned
│   ├── embodied_perception/        # scaffold: perception integration planned
│   ├── embodied_scene/             # scaffold: scene understanding planned
│   ├── embodied_skills/            # scaffold: manipulation skills planned
│   ├── embodied_task_planning/     # scaffold: local LLM planning planned
│   ├── embodied_executive/         # scaffold: behavior-tree executive planned
│   ├── embodied_bringup/           # scaffold + verified env_probe diagnostic node
│   └── embodied_eval/              # scaffold: independent evaluation planned
├── tests/                          # unit, integration, architecture, fixtures
├── benchmarks/                     # splits, profiles, instruction families (NOT RUN)
├── docs/                           # architecture, setup, interfaces, testing, etc.
│   └── media/                      # synthetic tabletop validation images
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

## Build and usage instructions

```bash
source scripts/env.sh
colcon build --symlink-install
```

The workspace root is a colcon workspace. The build compiles all 10 packages,
including custom interfaces generated with `rosidl`.

After building, verify package and environment integration with the diagnostic
probe node:

```bash
source scripts/env.sh
ros2 interface show embodied_interfaces/msg/SceneGraph
ros2 run embodied_bringup env_probe
```

`ros2 run embodied_bringup env_probe` reports the interpreter, rclpy and
pydantic module locations, performs a ROS 2 publisher/subscriber handshake on
`/embodied/env_probe`, and exits cleanly. It is an environment diagnostic node,
not a manipulation capability.

Resource profiles are selected through YAML configuration under
`config/profiles/`:

| Profile | Description | Validation status |
| --- | --- | --- |
| `cpu_only` | All foundation-model and LLM inference on CPU; zero GPU residency; `num_gpu=0`; RAM monitoring | **Validated** |
| `gpu_split` | Optional GPU acceleration with at most one resident GPU model, sequential residency, release after inference, and GPU memory/temperature guards | Defined and validation-tested; GPU execution not validated |
| `gpu_full` | Multiple resident GPU models only when measured hardware capacity and thermal headroom support it | Defined and validation-tested; GPU execution not validated |

## Testing and validation

```bash
source scripts/env.sh

ruff check .
ruff format --check .
pytest -m unit tests
colcon build --symlink-install
colcon test
colcon test-result --verbose
pytest -m architecture tests/architecture
pytest -m integration tests

./scripts/run_tests.sh --tier unit
./scripts/run_tests.sh --tier integration
./scripts/run_tests.sh --tier sim
./scripts/run_tests.sh --tier models
./scripts/run_tests.sh --tier all
```

Test markers include `unit`, `integration`, `sim`, `models`, `gpu`, `slow`,
`mock`, and `architecture`. Foundation-model and local-LLM validation scripts
run CPU-only and are kept out of the lightweight CI path because they require
downloaded model weights or a local Ollama service; GPU tests remain opt-in and
are not implemented in the current baseline.

Validation evidence is written under the gitignored `artifacts/` directory.
Detailed test categories, commands, CI coverage, and measured results are in
[docs/TESTING.md](docs/TESTING.md).

### Dependency compatibility and functional validation results

All checks below ran locally on CPU with genuine execution (not import-only
smoke checks):

| Validation area | Result | Key observation | Runtime |
| --- | --- | --- | --- |
| ROS 2 + Python integration | **PASS** | 10 packages discovered; generated interfaces queried; `ros2 run env_probe` imported venv-only pydantic with clean shutdown | 8.643 s |
| MuJoCo + Franka Panda | **PASS** | 13 joints / 8 actuators identified; 1000 steps to 2.000 s finite; 640×480 RGB and float32 metric depth rendered | 32.213 s |
| Mink IK | **PASS** | Reachable target solved in 2 iterations; 0.2701 mm position error, 5.976e-5 rad orientation error; within limits | 4.111 s |
| OMPL motion planning | **PASS** | 7-DOF RRT-Connect path in 2.92 ms; bounds respected; invalid obstacle midpoint rejected; 126 segment samples valid | 0.031 s |
| Grounding DINO Tiny + SAM 2.1 | **PASS** | 5 real CPU detections and 5 non-empty aligned masks; sequential model load/release; peak RSS 2470.05 MiB | 84.778 s |
| Open3D RGB-D reconstruction | **PASS** | 228,113 metric points; tabletop plane at z=0.26069 m (0.78 mm from known plane); PLY saved | 5.399 s |
| Local Ollama + Qwen3 | **PASS** | Schema-guided symbolic action validated by Pydantic; 4 malformed/unsupported cases rejected; `size_vram=0`, model unloaded | 56.406 s first run |
| py_trees compatibility | **PASS** | Sequence/Selector success and failure semantics verified; `py_trees_ros` availability checked | 0.847 s |
| TOPPRA time parameterization | **PASS** | 0.872 s trajectory; monotonic timestamps; max velocity 1.2101 rad/s (limit 1.5); max accel 3.0000 rad/s² (limit 3.0) | 4.879 s |

## Performance measurements

The following measurements were collected on the audited laptop (WSL2 Ubuntu
24.04, AMD Ryzen 7 7735HS, 8 logical CPUs, 9.7 GiB RAM, RTX 4050 Laptop GPU
unused for compute). They are dependency/functional validation measurements,
**not** full-system benchmark results:

| Measurement | Observed value |
| --- | --- |
| MuJoCo physics | 1000 steps in 0.0357 s (~28,009 steps/s) |
| MuJoCo offscreen RGB rendering | 182.70 ms average (10 iterations after warmup) |
| MuJoCo offscreen depth rendering | 27.01 ms average (10 iterations after warmup) |
| Mink IK solve | 9.802 ms, 2 iterations; 0.2701 mm position error, 5.976e-5 rad orientation error |
| OMPL RRT-Connect planning | 2.921 ms; 7 states; path length 2.5807 |
| Grounding DINO Tiny inference (CPU) | 42.545 s inference; 1.791 s model load |
| SAM 2.1 Hiera Tiny inference (CPU) | 16.647 s inference; 0.332 s model load |
| Open3D reconstruction | 228,113 points; 16,661 outliers removed; 100,450 plane inliers; 0.463 s reconstruction runtime |
| Local LLM inference (CPU, `qwen3:1.7b`) | First run wall 49.234 s (load 38.84 s, eval 8.297 s, 28 tokens, 3.375 tok/s); standalone auto-start rerun wall 162.08 s under concurrent test load |
| Peak process memory | Simulation smoke 491.28 MiB; foundation-model smoke 2470.05 MiB; LLM script 36.12 MiB (model itself ~1.89 GB in Ollama) |
| GPU memory usage | 0 MiB for validated CPU workloads; GPU-accelerated inference **NOT MEASURED** |
| Trajectory timing | TOPPRA: 0.8716 s duration, 201 samples, timestamps strictly increasing, endpoints consistent |

GPU temperature telemetry was available via `nvidia-smi` (~56–61 °C observed);
CPU thermal telemetry was unavailable, so CPU-only validation was preferred.

## Demonstrations

The images below were generated from a synthetic tabletop fixture and real
CPU-only inference using the pinned pretrained models. They demonstrate
dependency compatibility and model outputs on a rendered scene; they are **not**
results from a complete autonomous manipulation system or benchmark evaluation.

![Synthetic tabletop RGB input](docs/media/tabletop_rgb.png)
*Synthetic tabletop scene rendered with MuJoCo offscreen EGL (640×480).*

![Grounding DINO Tiny detection overlay](docs/media/tabletop_detection_overlay.png)
*Real Grounding DINO Tiny detections: blue container, red cube, yellow block,
green block, and table with confidence scores.*

![SAM 2.1 Hiera Tiny segmentation overlay](docs/media/tabletop_segmentation_overlay.png)
*Real SAM 2.1 Hiera Tiny masks generated from the detected bounding boxes.*

Additional artifact: [depth visualization](docs/media/tabletop_depth_vis.png).
See [docs/media/README.md](docs/media/README.md) for details and attribution.

## Current limitations

- **Foundation-stage implementation only:** functional robotics nodes are not
  yet implemented. The repository provides validated environment tooling,
  package scaffolding, compiled provisional v0 interfaces, configuration,
  architecture checks, benchmark definitions, and dependency-level functional
  validation. It cannot yet autonomously interpret instructions or manipulate
  objects in simulation.
- **Benchmarks not executed:** all benchmark profiles and metrics are defined,
  but no benchmark episodes have been run. No quantitative manipulation
  performance claims are made.
- **CPU inference latency:** foundation-model and local-LLM inference on CPU are
  relatively slow (e.g., ~42.5 s Grounding DINO Tiny, ~16.6 s SAM 2.1, tens of
  seconds to minutes for cold local LLM requests on the audited laptop).
- **GPU execution not validated:** CUDA PyTorch wheels are specified but only the
  CPU-only profile has been validated.
- **Optional interactive viewer:** the WSLg GLFW interactive viewer probe timed
  out; headless EGL rendering is validated and preferred for automation.
- **Library notes:** `py_trees_ros` requires an admin apt installation; OMPL
  2.0.3 emits nanobind leak diagnostics at shutdown with exit code 0; SAM 2.1
  emits a model-type warning through Transformers `Sam2Model` while producing
  valid masks.
- **Visualization gap:** no dedicated `franka_description` ROS package was found
  in the configured apt cache; TF/visualization mapping will be addressed with
  the simulation integration.

## Planned capabilities

The feature-based technical roadmap is maintained in
[docs/ROADMAP.md](docs/ROADMAP.md). Planned capabilities, none yet implemented:

- **Configurable tabletop simulation and ROS 2 integration:** MuJoCo tabletop
  scenario, `sim_node` as single actuator owner, simulated clock, joint states,
  camera topics with aligned metric depth, TF hierarchy and TCP frame, and
  trajectory/gripper action execution.
- **Kinematics, collision-aware motion planning, and safety monitoring:** Mink IK
  and planning services, isolated MuJoCo planning model, OMPL planning, TOPPRA
  trajectory timing, safety status, and emergency-stop/reset services.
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
- **Integrated evaluation and benchmarking:** independent evaluator isolated in
  explicit evaluation mode, experiment runner, metrics computation, and execution
  of the defined smoke/standard/extended benchmark profiles.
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
  license files retained.
- **Grounding DINO Tiny** (`IDEA-Research/grounding-dino-tiny`, revision
  `a2bb814dd30d776dcf7e30523b00659f4f141c71`), Apache-2.0.
- **SAM 2.1 Hiera Tiny** (`facebook/sam2.1-hiera-tiny`, revision
  `de431c4043854a71d8101e17995dfe596bf101a5`), Apache-2.0.
- **Qwen3** models (Apache-2.0) served locally via **Ollama** (MIT). Model
  weights are never committed to this repository.
- Other major dependencies include MuJoCo (Apache-2.0), Mink (Apache-2.0), OMPL
  (BSD-3-Clause), TOPPRA (MIT), Open3D CPU (MIT), PyTorch/TorchVision
  (BSD-3-Clause), Transformers (Apache-2.0), and ROS 2 Jazzy (Apache-2.0).
