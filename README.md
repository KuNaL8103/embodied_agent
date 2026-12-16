# embodied_agent

Training-Free Language-Guided Autonomous Robotic Manipulation and Planning
Framework Using MuJoCo, ROS 2 Jazzy, and Pretrained Foundation Models.

[![CI](https://github.com/KuNaL8103/embodied_agent/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/KuNaL8103/embodied_agent/actions/workflows/ci.yml)

[Repository](https://github.com/KuNaL8103/embodied_agent) · [Architecture](docs/ARCHITECTURE.md) · [Setup](docs/SETUP.md) · [Interfaces](docs/INTERFACES.md) · [Testing](docs/TESTING.md) · [Benchmarks](docs/BENCHMARKS.md) · [Roadmap](docs/ROADMAP.md) · [Troubleshooting](docs/TROUBLESHOOTING.md)

> **Current milestone: Task 1 COMPLETE (verified foundation).** This repository
> does **not** yet implement autonomous manipulation, perception-driven grasping,
> LLM task execution, or behavior-tree recovery end to end. Those capabilities
> belong to Tasks 2–10. Task 1 verified the environment, package scaffolding,
> provisional ROS interfaces, architecture boundaries, benchmark definitions,
> and real dependency smoke tests (CPU-only).

## Objective

Build a fully autonomous robotic manipulation framework capable of interpreting
natural-language instructions, perceiving its surroundings, understanding
spatial relationships, generating validated symbolic task plans, and executing
manipulation tasks with a Franka Panda arm in MuJoCo.

## Motivation

- **Training-free:** pretrained foundation models only; no reinforcement
  learning, imitation learning, fine-tuning, neural-network training, or
  demonstration-dataset collection.
- **Local and reproducible:** CPU-only execution validated; no paid APIs,
  mandatory cloud services, or cloud GPU dependency.
- **Safe and honest:** the local LLM never emits executable code, shell
  commands, raw actuator commands, or joint trajectories. All plans undergo
  deterministic schema and semantic validation. No live-scene weld constraints
  or object teleportation are used to fake success. Autonomous components never
  consume privileged simulator ground truth.
- **Minimal dependencies:** direct MuJoCo, Mink, and OMPL integration; no
  MoveIt 2 or `ros2_control` unless later justified.

## Target end-to-end pipeline

```text
Natural-language instruction
  -> Object-query extraction
  -> RGB-D perception (event-driven)
  -> Grounding DINO Tiny open-vocabulary detection
  -> SAM 2.1 Hiera Tiny instance segmentation
  -> Open3D 3D point-cloud reconstruction
  -> Object localization and tracking
  -> Structured spatial scene graph
  -> Local LLM symbolic task planning (Qwen3 via Ollama)
  -> Deterministic action-plan validation
  -> Behavior-tree execution (py_trees)
  -> Geometric grasp generation
  -> Mink inverse kinematics
  -> Collision-aware OMPL motion planning
  -> TOPPRA trajectory time parameterization
  -> Feedback-based simulation execution (MuJoCo via ROS 2 Jazzy)
  -> Outcome verification
  -> Failure recovery and replanning
```

Only the Task 1 foundation and dependency validations are implemented now.

## High-level architecture

```mermaid
flowchart TB
    NL[Instruction] --> LLM[Local LLM planner]
    LLM --> VAL[Deterministic validation]
    VAL --> BT[Behavior-tree executive]
    BT --> SK[Reusable skills]
    BT --> PER[Event-driven perception workers]
    PER --> SG[Spatial scene graph]
    SG --> BT
    SG --> PLAN[Mink IK + OMPL + TOPPRA]
    PLAN --> SIM[MuJoCo Franka Panda / ROS 2 Jazzy]
    SIM --> BT
    SIM -. eval_mode only .-> EVAL[Independent evaluator]
```

Key decisions D1–D12 (single actuator owner, simulation time, event-driven
perception, isolated planning state, reusable skills, deterministic ambiguity
handling, privileged-state isolation, reactive behavior trees, spatial/RGB-D
conventions, inference isolation, minimal dependencies) are defined in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Technology stack (verified in Task 1)

| Area | Verified choice | Version / revision |
| --- | --- | --- |
| OS / middleware | Ubuntu 24.04 LTS, ROS 2 Jazzy, Python 3.12 | Python 3.12.3 |
| Physics simulator | MuJoCo | 4.0.1 |
| Robot model | MuJoCo Menagerie Franka Emika Panda (Apache-2.0) | commit `c78175e250ba36b0c131b8886bdce64eb77bb22a` |
| Kinematics | Mink (`daqp` solver) | 1.4.0 |
| Motion planning | OMPL (official wheel, RRT-Connect) | 2.0.3 |
| Trajectory timing | TOPPRA (selected; Ruckig evaluated) | 0.6.11 |
| Detection | Grounding DINO Tiny via Transformers (pinned) | rev `a2bb814d…` |
| Segmentation | SAM 2.1 Hiera Tiny via Transformers (pinned) | rev `de431c40…` |
| ML runtime | PyTorch CPU + TorchVision CPU | 2.6.0+cpu / 0.21.0+cpu |
| Geometry | Open3D CPU (headless) | 0.20.0 |
| Local LLM | Ollama + Qwen3 | Ollama 0.40.22; `qwen3:1.7b` smoke model (Qwen3-4B tags verified) |
| Schemas | Pydantic v2 | 2.14.4 |
| Behavior trees | py_trees (`py_trees_ros` unavailable without apt admin) | 2.6.0 |
| Foundation libs | NumPy (apt ABI baseline), SciPy, OpenCV headless, Pillow | 1.26.4 / 1.12.0 / 4.11.0.86 / 10.2.0 |
| Engineering | colcon, pytest, Ruff, GitHub Actions | pytest 8.4.2, Ruff 0.17.7 |

## Repository structure

```text
embodied_agent/
├── .github/workflows/ci.yml        # CPU CI on official ros:jazzy-ros-base container
├── AGENTS.md, CLAUDE.md            # canonical agent instructions + minimal reference
├── CHANGELOG.md, LICENSE, README.md, pyproject.toml
├── requirements/                   # pinned runtime, CPU/CUDA torch, dev, constraints
├── config/
│   ├── robot.yaml, simulation.yaml, perception.yaml
│   └── profiles/{cpu_only,gpu_split,gpu_full}.yaml
├── scripts/
│   ├── audit_env.sh, setup_env.sh, env.sh
│   ├── fetch_assets.sh, download_models.sh, run_tests.sh
│   └── smoke/                      # smoke_01..smoke_09 + scene fixture + reporting
├── src/
│   ├── embodied_interfaces/        # ament_cmake + rosidl, 6 msg / 8 srv / 5 action
│   ├── embodied_sim/               # scaffold (Task 2)
│   ├── embodied_motion/            # scaffold (Task 3)
│   ├── embodied_perception/        # scaffold (Task 4)
│   ├── embodied_scene/             # scaffold (Task 5)
│   ├── embodied_skills/            # scaffold (Task 6)
│   ├── embodied_task_planning/     # scaffold (Task 7)
│   ├── embodied_executive/         # scaffold (Task 8)
│   ├── embodied_bringup/           # scaffold + verified env_probe diagnostic node
│   └── embodied_eval/              # scaffold (Task 9)
├── tests/                          # unit, integration, architecture, fixtures
├── benchmarks/                     # splits.yaml, profiles/, families/
├── docs/                           # architecture, setup, interfaces, testing, etc.
│   └── media/                      # small genuine Task 1 smoke images
└── assets/                         # README; external assets are downloaded and gitignored
```

## Installation (verified procedure)

Requirements: Ubuntu 24.04 LTS, ROS 2 Jazzy (with `colcon` and `rosdep`), Python
3.12, `git`, `cmake`, `build-essential`, `curl`. See [docs/SETUP.md](docs/SETUP.md)
for the full audit and details.

```bash
git clone https://github.com/KuNaL8103/embodied_agent.git
cd embodied_agent
git checkout main

# Isolated project environment (CPU-only default; no sudo pip)
./scripts/setup_env.sh

# Source ROS 2 Jazzy, .venv, local discovery and venv dependency bridge
source scripts/env.sh

# Pinned external assets and model snapshots (gitignored)
./scripts/fetch_assets.sh
./scripts/download_models.sh

# Build all 10 ROS 2 packages and interfaces
colcon build --symlink-install
```

### Important environment findings

- `python3.12-venv`/`ensurepip` may be absent without sudo; `setup_env.sh`
  bootstraps pip inside `.venv` using official `get-pip.py` only.
- colcon/ament_python console scripts use `#!/usr/bin/python3`; `scripts/env.sh`
  adds only `.venv/lib/python3.12/site-packages` to `PYTHONPATH` and sets
  `PYTHONNOUSERSITE=1`, hiding `~/.local` while keeping apt NumPy 1.26.4.
- Local Ollama 0.40.22 is installed user-locally without sudo; local Qwen3
  model retrieval and service commands are documented in
  [docs/SETUP.md](docs/SETUP.md).

## Build and test commands

```bash
source scripts/env.sh

ruff check .
ruff format --check .
pytest -m unit tests             # CPU unit + architecture marker tests
colcon build --symlink-install
colcon test
colcon test-result --verbose
pytest -m integration tests      # after build
./scripts/run_tests.sh --tier unit
./scripts/run_tests.sh --tier integration
./scripts/run_tests.sh --tier sim
./scripts/run_tests.sh --tier models
./scripts/run_tests.sh --tier all
```

Test tiers and actual verified counts/evidence are in
[docs/TESTING.md](docs/TESTING.md). Smoke tests are individually executable
under `scripts/smoke/` and write machine-readable evidence to gitignored
`artifacts/task_1/`.

## Resource profiles

| Profile | Description | Task 1 status |
| --- | --- | --- |
| `cpu_only` | All foundation-model and LLM inference on CPU; zero GPU residency; `num_gpu=0`; RAM monitoring | **Validated** |
| `gpu_split` | Optional GPU acceleration with at most one resident GPU model, sequential residency, release after inference, GPU memory/temperature guards | Defined and validation-tested; **GPU execution not validated** |
| `gpu_full` | GPU acceleration for multiple components only when measured hardware capacity and thermal headroom support it | Defined and validation-tested; **GPU execution not validated** |

The audited laptop has an RTX 4050 Laptop GPU (6 GiB VRAM) but no readable CPU
temperature telemetry; CPU-only is the Task 1 validated profile.

## Verified Task 1 smoke-test evidence

All nine mandatory smoke-test categories passed locally on CPU (artifacts are
gitignored under `artifacts/task_1/`; summary in [docs/TESTING.md](docs/TESTING.md)):

| Smoke test | What was genuinely verified | Status |
| --- | --- | --- |
| 1. ROS 2 + Python | Jazzy env, local discovery, 10 packages, interfaces, `ros2 run env_probe` imports venv-only pydantic, clean shutdown | PASS |
| 2. MuJoCo + Franka Panda | Actual Menagerie Panda loaded, 1000 finite steps, 640x480 RGB + float32 depth rendered via EGL | PASS |
| 3. Mink IK | Reachable offset target solved in 2 iterations; 0.270 mm position error, 5.98e-5 rad orientation error, within limits | PASS |
| 4. OMPL | 7-DOF RRT-Connect path with joint bounds and rejected invalid obstacle region; 7 states in 2.92 ms | PASS |
| 5. Foundation models | Real CPU Grounding DINO Tiny detections (5 objects) and SAM 2.1 Hiera Tiny masks; sequential residency | PASS |
| 6. Open3D RGB-D | 228,113 metric points; 100,450 tabletop plane inliers (z=0.2607 m, 0.78 mm from known plane); PLY saved | PASS |
| 7. Ollama local LLM | Local `qwen3:1.7b` CPU inference (`size_vram=0`), schema-guided JSON, Pydantic validation, invalid cases rejected, model unloaded | PASS |
| 8. Behavior tree | py_trees 2.6.0 Sequence/Selector success/failure and tick semantics verified; `py_trees_ros` availability checked | PASS |
| 9. Trajectory timing | TOPPRA 0.6.11 selected: 0.872 s trajectory, monotonic timestamps, max vel 1.210/1.5 rad/s, max acc 3.000/3.0 rad/s²; Ruckig evaluated | PASS |

Optional checks: WSLg GLFW interactive viewer probe timed out (headless EGL
rendering is verified); GPU-accelerated inference, RViz description, and
`py_trees_ros` were not required and remain optional/future.

![Task 1 detections on synthetic tabletop fixture](docs/media/task1_detection_overlay.png)
![Task 1 segmentation overlay](docs/media/task1_segmentation_overlay.png)

## Current project status

- **Completed and verified:** Task 1 foundation — environment audit/reproducible
  setup, venv/ROS bridge, 10 package scaffolds, compiled provisional v0
  interfaces, architecture/decision docs, privileged boundary static tests,
  benchmark architecture, 9 smoke tests, CI workflow.
- **Partially implemented:** Only `embodied_bringup.env_probe` is a working ROS
  node (diagnostic). Interface definitions exist but no functional robotics
  service/action servers exist yet.
- **Planned / not implemented:** Tasks 2–10 (simulation node, kinematics/planning,
  perception nodes, scene graph node, skills, LLM planner node, executive BT,
  evaluation node, benchmarks, final release).
- **Blocked:** No critical Task 1 blockers. Optional items: GPU acceleration not
  validated, `py_trees_ros` requires admin apt, interactive WSLg viewer timed
  out, no dedicated Franka ROS description package found.

### Development roadmap checklist

- [x] Task 1 — Repository initialization, environment audit, architecture and CI
- [ ] Task 2 — MuJoCo Franka Panda simulation and ROS 2 integration
- [ ] Task 3 — Kinematics, collision-aware motion planning and control
- [ ] Task 4 — Open-vocabulary visual perception
- [ ] Task 5 — 3D scene understanding and spatial reasoning
- [ ] Task 6 — Autonomous geometric manipulation skills
- [ ] Task 7 — Local LLM task reasoning and symbolic planning
- [ ] Task 8 — Behavior tree execution and autonomous recovery
- [ ] Task 9 — Full-system integration and quantitative benchmarking
- [ ] Task 10 — Final hardening, documentation and project release

Detailed task deliverables and acceptance criteria: [docs/ROADMAP.md](docs/ROADMAP.md).

## Development workflow

- All future development takes place directly on `main`.
- Every successfully verified task is committed and pushed directly to
  `origin/main`; routine development does not require pull requests.
- `README.md` is updated after every task before committing and pushing.
- The historical `dev` branch is preserved and not deleted; never force-push or
  rewrite history.
- Task 10 creates the final stable release directly from `main`, without
  requiring a development-branch merge.

## Known limitations

- Functional robotic nodes are scaffolds only; the system cannot yet manipulate
  objects. Smoke tests validate dependency/technical foundation, not a complete
  autonomous manipulation system.
- CPU-only inference is slower (e.g., ~42.5 s Grounding DINO Tiny, ~16.6 s SAM
  2.1, ~49 s cold-load local LLM smoke request on the audited laptop). No GPU
  benchmark was executed.
- Optional interactive viewer timed out under WSLg; headless rendering works.
- OMPL 2.0.3 wheel prints nanobind leak diagnostics on shutdown (exit code 0).
- SAM 2.1 checkpoint emits a model-type warning through Transformers `Sam2Model`
  but produced valid masks; revisit in Task 4.
- All benchmark tables remain **NOT RUN**; no invented metrics.

## Licensing and attribution

Project code is licensed under Apache-2.0 (see `LICENSE`; chosen because the
initial empty repository had no license). Third-party dependencies and models
retain their own licenses; see [docs/SETUP.md](docs/SETUP.md) for the verified
dependency/license table. Key model/asset attributions:

- Franka Emika Panda model from MuJoCo Menagerie (commit
  `c78175e250ba36b0c131b8886bdce64eb77bb22a`), Apache-2.0; assets downloaded into
  gitignored `assets/external/` with license files retained.
- Grounding DINO Tiny (`IDEA-Research/grounding-dino-tiny`) Apache-2.0.
- SAM 2.1 Hiera Tiny (`facebook/sam2.1-hiera-tiny`) Apache-2.0.
- Qwen3 Apache-2.0; Ollama MIT.
- Model weights and external assets are never committed to git.

Detailed environment, compatibility deviations, and troubleshooting are in
[docs/SETUP.md](docs/SETUP.md) and [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md).
