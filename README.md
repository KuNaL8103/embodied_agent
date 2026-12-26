# embodied_agent

**Training-free, language-guided robotic manipulation and planning in simulation with MuJoCo, ROS 2 Jazzy, and pinned local foundation models.**

[![CI](https://github.com/KuNaL8103/embodied_agent/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/KuNaL8103/embodied_agent/actions/workflows/ci.yml)

[Architecture](docs/ARCHITECTURE.md) · [Setup](docs/SETUP.md) · [Testing](docs/TESTING.md) · [Benchmarks](docs/BENCHMARKS.md)

> **Release v0.1.0** — CPU-only validated; no training/fine-tuning, paid APIs, cloud services, or physical robot.

## Overview

`embodied_agent` converts natural-language instructions into validated symbolic plans and executes them via perception, scene understanding, motion planning, and manipulation skills in MuJoCo Franka Panda simulation.

Local models handle perception/planning; deterministic validation, collision checking, safety supervision, and independent evaluation remain authoritative. Privileged simulator state is isolated behind an evaluation boundary.

## Architecture

```mermaid
flowchart TB
    NL[Instruction] --> PLAN[LLM planner]
    PLAN --> BT[Executive]
    BT --> PER[Perception]
    PER --> SCENE[Scene graph]
    SCENE --> BT
    BT --> SKILL[Skills]
    SKILL --> MOTION[Mink IK · OMPL · TOPPRA]
    MOTION --> SIM[sim_node: MuJoCo/ROS 2]
    SIM --> BT
    SIM -->|snapshots| RENDER[Renderer]
    RENDER -->|RGB-D| SIM
    SIM -. eval_mode .-> EVAL[Evaluator]
```

- **Simulation:** `sim_node` owns physics/state/TF/controllers/safety; rendering runs in a spawned child.
- **Perception/scene:** event-driven detection/segmentation feeds RGB-D reconstruction, geometry, obstacles, tracking, relations, scene graphs.
- **Motion/safety:** isolated collision scene, Mink IK, OMPL, TOPPRA timing, trajectory execution, safety monitor.
- **Planning/executive:** local Ollama symbolic planning with deterministic guards/repair and a `py_trees` executive with bounded recovery/verification. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Implemented capabilities

- **Simulation/ROS 2:** seeded scenes, calibrated RGB-D, TF/clock/joints, trajectory/gripper controllers, contact monitoring, latched e-stop/reset, eval-only boundary.
- **Process-isolated rendering:** spawned child with private MuJoCo/EGL, immutable snapshots, latest-only queue, generation/scenario filtering, reset reload, bounded crash diagnostics, no auto-restart, thread caps.
- **Perception:** pinned Grounding DINO Tiny + SAM 2.1 Hiera Tiny worker, synchronized observations, color/region logic, RLE masks, ambiguity handling, targeted queries.
- **Scene:** calibrated back-projection, table plane, geometry/localization, container decomposition, unknown obstacles, tracking, relations, collision payloads.
- **Motion/safety:** Mink IK, isolated collision scene, carried-object planning, MuJoCo checks, OMPL RRT-Connect/direct baseline, TOPPRA timing, executor, safety monitor.
- **Skills:** deterministic grasp/placement synthesis, holding/release/retreat/push/stack cores, catalog export, `/skills/execute`, holding-state reconciliation.
- **Planning:** deterministic grounding/ambiguity/unsafe guards, strict Pydantic schemas, loopback Ollama client with digest verification, symbolic validation, bounded repair.
- **Executive/unified:** `py_trees` executive with bounded recovery, cancellation, traces, `/bt/snapshot`, fresh-observation verification; unified launch, readiness probe, CLI, manifests, runner, evaluation.

## Verified results

Genuine component/bounded-qualification results (CPU-only; **not** full-system held-out benchmarks); details and sample sizes in [docs/TESTING.md](docs/TESTING.md) and [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

| Area | Headline result and provenance |
| --- | --- |
| Calibration and renderer | **1.504 mm** error; bit-exact RGB-D, **0.601 s** startup, **377.0/378.1 ms** frame, **0.0/14.5 ms** heartbeat (offline/ROS). |
| Motion | IK **40/40**; OMPL **50/50 + 50/50**; ROS execution **50/50 + 50/50** zero unintended contacts; timing **100/100**; carried transport succeeded. |
| Perception | **40/40** ROS scenes; recall 98.6% block family (71/72), 100% cube (54/54), 94.4% rectangular (17/18), 88.6% cylinder (39/44), 97.5% container (39/40); precision 54.3%, mask IoU 0.970 (pinned models). |
| Scene understanding | **40/40** offline; **219/238** (92.0%) matched; XY median **4.04 mm**; relations 97.23% zero contradictions; unknown obstacles 19/19; live **20/20** zero unintended contacts (dev scenes). |
| Skills | Controlled fixture **76/80 (95.0%)** (non-autonomous); live pilot **5/5 cases / 9/9 skills**; runtime **1/1** (516.31 s). |
| Planning | 46 cases/20 families; selected `qwen2.5:1.5b-instruct` **43/46 (93.5%)**, feasible 25/28, post-repair 89.3%, wall 31.3 s, RSS 2537 MiB; comparison `qwen3:1.7b` **46/46**, wall/RSS 37.5 s/6138 MiB; ROS 10/10 (dev manifest). |
| Executive/unified | **13/13** current (2 nominal + 11 fault; 43 preserved attempts; one disclosed operator reset); unified seed 1012 `eval_mode=false` **PASS**: 461.5 s/404.9 s CLI, independent public-scene checks, `NOMINAL`, zero contact faults/resets (bounded). |
| Verification | **521 unit**, **50 architecture**, **16 sim**, **12 render**, **45 integration**, **2 models**; colcon 22/22; manifest verify PASS; CI green. |

## Benchmark status

| Profile / cohort | Status |
| --- | --- |
| Smoke 12 v1 (`b4395f69…`) | **EXECUTED — host-stall-dominated:** 12/12 terminal, 18 attempts, 1/12 pre-existing success, 0 skills; not a reliability estimate. |
| Corrected Smoke v2 | **BLOCKED/PARTIAL:** protocol passes; executed `0929837f…` 3 `infrastructure_interruption`/9 `not_run`; final refrozen `e4c7ebd6…` 0 attempts. |
| Consolidated 80, deferred 20/33, Standard 50, Extended 100, ablations, held-out | **NOT RUN**; seeds `9001–9100` untouched. |

Live retry blocked by WSL2 host: **1186.5–1309.8 MiB** free host RAM of 15676.8 MiB, **91–92%** load, **4273.4 MiB** commit headroom, no CPU thermal telemetry. Need ≥6–8 GiB free (≥32 GiB host), canary <0.25 s, no heavy paging, thermal verified; no thresholds weakened. See [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Technology stack

| Area | Validated choices |
| --- | --- |
| OS/middleware | Ubuntu 24.04 LTS, ROS 2 Jazzy, Python 3.12.3 |
| Simulation | MuJoCo 4.0.1; Menagerie Franka Panda `c78175e…`; Mink 1.4.0; OMPL 2.0.3; TOPPRA 0.6.11 |
| Perception/scene | Grounding DINO Tiny `a2bb814…`; SAM 2.1 Hiera Tiny `de431c4…`; PyTorch/TorchVision 2.6.0/0.21.0+cpu; Transformers 4.57.6; Open3D CPU 0.20.0 |
| Planning/executive | Ollama 0.40.22; `qwen2.5:1.5b-instruct` selected (`65ec0654…`), `qwen3:1.7b` comparison (`8f68893c…`), `qwen3:4b` calibration only; Pydantic 2.14.4; py_trees 2.6.0 |
| Engineering | NumPy 1.26.4, SciPy 1.12.0, colcon, pytest 8.4.2, Ruff 0.17.7, GitHub Actions CI |

## Repository structure

```text
embodied_agent/
├── src/          # 10 ROS 2 packages: interfaces, sim, motion, perception, scene, skills, planning, executive, bringup, eval
├── config/       # robot/sim/camera/perception/scene/motion/safety/skills/planning/executive configs, profiles, scenarios
├── scripts/      # setup/env/assets/models, CLI, validation/qualification runners, demos, smoke tests
├── benchmarks/   # splits, profiles, families, frozen manifests + archive
├── tests/        # unit, architecture, integration, sim, render, models
├── docs/         # architecture, setup, interfaces, testing, benchmarks, troubleshooting, roadmap, changelog, attribution, media
├── requirements/ # pinned runtime/PyTorch/dev
└── .github/      # CPU-only CI; LICENSE (Apache-2.0); README.md
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quick start

**Requirements:** Ubuntu 24.04 LTS, ROS 2 Jazzy, Python 3.12, `git`, `cmake`, `build-essential`, `curl`; Ollama/model setup: [docs/SETUP.md](docs/SETUP.md).

```bash
git clone https://github.com/KuNaL8103/embodied_agent.git
cd embodied_agent
./scripts/setup_env.sh
source scripts/env.sh
./scripts/fetch_assets.sh
./scripts/download_models.sh
colcon build --symlink-install
```

Start the full CPU-only stack (`eval_mode=false`; start local Ollama first):

```bash
ros2 launch embodied_bringup system.launch.py \
  scenario:=basic_pick_place seed:=1012 headless:=true viewer:=false \
  eval_mode:=false camera_rate:=0.25 resource_profile:=cpu_only \
  planner_model:=qwen2.5:1.5b-instruct planner_keep_alive:=0s rviz:=false
```

Submit an instruction from another shell:

```bash
source scripts/env.sh
python3 scripts/instruction_cli.py \
  "Pick up the red cube and place it inside the blue container." --timeout 1500
```

Run tests ([docs/TESTING.md](docs/TESTING.md)):

```bash
pytest -m unit tests
pytest -m architecture tests/architecture
pytest -m "sim and not render" tests
pytest -m "integration and not render and not models" tests
colcon test && colcon test-result --verbose
python3 scripts/validation/benchmark_manifests.py verify
```

## Resource requirements and current limitations

- **Host/WSL2:** CPU-only validated; live runs need a quiet host with ≥6–8 GiB free RAM (≥32 GiB host), no heavy paging, canary <0.25 s, thermal headroom. Current 16 GiB WSL2 host lacks headroom/thermal telemetry; benchmarks blocked.
- **CPU/perception/scene:** perception tens of seconds/scene (~2 GiB worker RSS), scene updates ~94 s, planning ~31–38 s/call; precision 54.3%, single-view masks, occlusion, symmetry-yaw ambiguity, conservative unknown obstacles; GPU profiles unvalidated.
- **Planning/safety/skills:** discretized collision checks (~0.02 rad), probabilistic OMPL with typed failures/benign shutdown warnings, simulation safety not hardware-certified; host stalls can trigger monitor e-stops; conservative grasps; bounded recovery/qualification not reliability estimates.
- **Renderer/optional:** renderer adds ~474 MiB RSS and ~0.6 s startup; crash/timeout stops frames until explicit reset (no auto-restart); `py_trees_ros` not installed (custom adapter); SAM 2.1 model-type warning; GPU/CUDA unvalidated.

## Demonstrations

| Perception | Scene | Motion | Planning |
| --- | --- | --- | --- |
| ![Detection](docs/media/open_vocabulary_detection.png) | ![Scene](docs/media/scene_rgb_instance_pointclouds.png) | ![Motion](docs/media/collision_aware_motion.gif) | ![Planning](docs/media/planning_evaluation.png) |

Manipulation skill demonstrations (controlled physical fixture: real MuJoCo
contact physics and skill execution, not autonomous perception):

| Pick & place | Relative placement | Two-block stack |
| --- | --- | --- |
| ![Pick and place](docs/media/pick_place_container.gif) | ![Relative placement](docs/media/relative_place.gif) | ![Two-block stack](docs/media/two_block_stack.gif) |

| Three-block stack | Push to region |
| --- | --- |
| ![Three-block stack](docs/media/three_block_stack.gif) | ![Push to region](docs/media/push_region.gif) |

Genuine outputs; captions, provenance, and licensing in [docs/media/README.md](docs/media/README.md).

## Documentation map

- [Architecture](docs/ARCHITECTURE.md) · [Interfaces](docs/INTERFACES.md) · [Setup](docs/SETUP.md) · [Testing](docs/TESTING.md)
- [Benchmarks](docs/BENCHMARKS.md) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Roadmap](docs/ROADMAP.md) · [Changelog](docs/CHANGELOG.md)
- [Attribution](docs/ATTRIBUTION.md) · [License](LICENSE) · [Media](docs/media/README.md)

## Roadmap

- **Implemented in v0.1.0:** simulation/ROS 2, isolated rendering, perception, scene understanding, motion planning/safety, skills, symbolic planning, executive, bringup/CLI, manifests/runner/evaluation.
- **Deferred until quiet host:** Smoke v2 live completion, 80-episode cohort, deferred 20/33, Standard 50/Extended 100, ablations, held-out seeds `9001–9100`.
- **Future work:** GPU profile validation; dedicated ROS eval node or `py_trees_ros` integration if justified. See [docs/ROADMAP.md](docs/ROADMAP.md).

## License and attribution

Project code/docs are Apache-2.0 ([LICENSE](LICENSE)). Third-party dependencies/models/assets/media retain licenses; see [docs/ATTRIBUTION.md](docs/ATTRIBUTION.md). Weights/assets are gitignored.
