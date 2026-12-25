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
[Troubleshooting](docs/TROUBLESHOOTING.md) ·
[Attribution](docs/ATTRIBUTION.md)

> **Release v0.1.0 — training-free, language-guided robotic manipulation in simulation.**
> A local-first robotics framework combining a MuJoCo Franka Panda tabletop
> simulation, ROS 2 Jazzy, calibrated RGB-D, pinned local foundation models,
> deterministic motion planning and symbolic validation. CPU-only execution is
> the validated profile; no model training/fine-tuning, paid APIs, cloud
> services, or physical robot hardware are required.
>
> **Implemented and verified:**
> - **Simulation and ROS 2:** single-owner `sim_node` physics/state, seeded
>   procedural tabletop scenes, process-isolated headless EGL/llvmpipe RGB-D
>   rendering, TF/clock/joint-state streams, trajectory and gripper controllers,
>   contact monitoring, latched safety/e-stop with explicit reset, and an
>   evaluation-only privileged boundary.
> - **Perception and scene understanding:** event-driven Grounding DINO Tiny +
>   SAM 2.1 Hiera Tiny inference in a dedicated worker process, deterministic
>   color/region and RLE-mask handling, calibrated RGB-D reconstruction,
>   geometry/localization, depth-derived unknown obstacles, persistent tracking,
>   deterministic spatial relations and validated scene graphs.
> - **Planning, skills and autonomy:** Mink IK, isolated collision scene, OMPL
>   RRT-Connect, TOPPRA timing, validated trajectory execution, independent
>   safety monitor, reusable geometric manipulation skills with holding-state
>   management, local Ollama/Qwen schema-constrained symbolic planning with
>   deterministic validation/repair, and a reactive `py_trees` behavior-tree
>   executive with bounded recovery, cancellation, tracing and fresh-
>   observation goal verification.
> - **System tooling:** unified `system.launch.py` bringup, readiness probe,
>   instruction CLI, versioned hash-bound benchmark manifests, resumable bounded
>   runner, process-isolated renderer diagnostics and independent system-level
>   evaluation (evaluator-only ground truth or `eval_mode=false` fresh public
>   scene graph).
>
> **Verified evidence (component and bounded qualifications — not a reliability
> benchmark):** RGB-D calibration error ≤1.504 mm; Mink IK 40/40; OMPL plans and
> ROS execution 50/50 obstacle-free + 50/50 obstacle cases; perception final
> 40/40 frozen ROS scenes with core-category recall 88.6–100% and matched-mask
> IoU 0.970 (overall precision 54.3%); scene understanding 40/40 offline and
> 20/20 live perception→scene→motion with zero unintended contacts; controlled
> physical fixture 76/80 (95.0%, disclosed non-autonomous); fresh live
> manipulation pilot 5/5 cases / 9/9 skills; frozen local symbolic planning
> 43/46 (93.5%) for the selected compact CPU model (comparison 46/46 with
> higher resource cost); bounded executive qualification 13/13 current cases
> (2 nominal + 11 evaluation-only fault scenarios); and one bounded unified
> end-to-end qualification on development seed 1012 (`eval_mode=false`) in
> 461.5 s with independent fresh public-scene evaluation, `NOMINAL` final safety
> and zero operator resets. See [Verified results summary](#verified-results-summary)
> and [docs/TESTING.md](docs/TESTING.md) for provenance, sample sizes, preserved
> failures and limitations.
>
> **Benchmark status:** the original frozen full-system Smoke 12 profile was
> attempted in bounded batches and is severely **host-stall-dominated**
> (12/12 episodes terminal, 18 attempts, one independent task success from a
> pre-existing spatial relation, zero skill executions); corrected Smoke v2
> protocol validation passes with zero findings, but live execution is
> **BLOCKED/PARTIAL** (3 scheduled episodes recorded under the preserved
> executed manifest: 3 `infrastructure_interruption`, 9 `not_run`; the final
> refrozen manifest has **0 attempts**). The consolidated 80-episode physical
> cohort, deferred nominal 20, deferred fault 33, Standard 50, Extended 100,
> configured ablations and held-out evaluation remain **NOT RUN**; held-out
> seeds `9001–9100` are untouched. Process-isolated rendering is implemented and
> verified offline/ROS, removing the previous in-guest GIL stall, but external
> WSL2 host resource pressure remains the blocker: a post-isolation preflight
> measured Windows host free physical RAM 1186.5–1309.8 MiB of 15676.8 MiB,
> physical load 91–92%, commit headroom 4273.4 MiB and no CPU thermal telemetry,
> so no full-stack stabilization launch was attempted. A quieter host with
> adequate physical RAM/CPU/thermal headroom is required before further live
> benchmark execution; no safety threshold, canary, seed, criterion or retry
> policy was weakened.
>
> **License:** project code is Apache-2.0 (see [LICENSE](LICENSE)); third-party
> dependency and model/asset attribution is documented in
> [docs/ATTRIBUTION.md](docs/ATTRIBUTION.md). Model weights and external assets
> are gitignored and never committed.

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

## Verified results summary

All figures below are genuine measured component results or explicitly bounded
qualifications on the CPU-only profile. They are **not** full-system held-out
benchmark results; detailed protocols, sample sizes, preserved failures and
caveats are in [docs/TESTING.md](docs/TESTING.md),
[docs/BENCHMARKS.md](docs/BENCHMARKS.md) and
[docs/media/README.md](docs/media/README.md).

| Area | Verified result | Scope / provenance |
| --- | --- | --- |
| Environment and build | 10 ROS 2 packages build with `colcon`; 22 package tests pass; pinned CPU-only environment audited | Ubuntu 24.04.4, Python 3.12.3, ROS 2 Jazzy; CPU-only profile |
| RGB-D calibration | Max noise-free back-projection error **1.504 mm** (target ≤2 mm); rendered depth error ≤0.0002 mm; calibrated intrinsics `fx=fy=579.4113`, `cx=319.5`, `cy=239.5` | Configured 640×480 camera; deterministic calibration scene |
| Motion planning and control | Mink IK **40/40**; OMPL RRT-Connect **50/50** obstacle-free + **50/50** obstacle plans timed; ROS trajectory execution **50/50 + 50/50** with zero unintended contacts/collisions/safety escalations; **100/100** timing validations with zero limit violations; controlled carried-object transport succeeded | Frozen development seeds; explicit obstacle/carry fixtures; component validation |
| Open-vocabulary perception | Final ROS validation **40/40 scenes**; core recall: block family 98.6% (71/72), cube 100% (54/54), rectangular block 94.4% (17/18), cylinder 88.6% (39/44), container 97.5% (39/40); overall detection precision 54.3%, recall 84.1%; matched-mask IoU mean 0.970; color conditional accuracy 97.3%; targeted queries 6/6; safety/concurrency checks 12/12 | Real pinned Grounding DINO Tiny + SAM 2.1 Hiera Tiny on frozen development scenes; evaluator masks; modest overall precision disclosed |
| RGB-D scene understanding | Offline **40/40** scenes; 219/238 visible ground-truth instances matched (92.0%); XY median error **4.04 mm** (p95 6.48 mm); height median 0.030 mm; support accuracy 100%; spatial-relation conditional accuracy 97.23% with zero contradictions; unknown obstacles covered 19/19 unmatched GT; live ROS perception→scene→motion **20/20** with zero unintended contacts | Frozen development scenes; single-view calibrated RGB-D; 20 live cases; independent evaluator metrics |
| Manipulation skills | Controlled physical fixture **76/80 success (95.0%)** with all family thresholds met (disclosed non-autonomous fixture); fresh perception-driven live ROS pilot **5/5 cases / 9/9 skills SUCCESS**; bounded one-episode runtime qualification **1/1 SUCCESS** (516.31 s) | Real MuJoCo contact physics; live pilot `eval_mode=false`; evidence preserved including failed/host-stalled attempts |
| Local symbolic planning | Frozen 46-case/20-family development evaluation: selected `qwen2.5:1.5b-instruct` **43/46 (93.5%)** outcomes correct, feasible plans 25/28, post-repair semantic valid 89.3%, wall mean 31.3 s, peak Ollama RSS 2537 MiB; comparison `qwen3:1.7b` **46/46 (100.0%)**, wall mean 37.5 s, peak RSS 6138 MiB; calibration 8/8 both; real-model ROS validation 10/10 checks | Separate 8-case calibration + frozen development manifest `cabcfefe…`; 28 model-planned + 18 deterministic guards; no execution by planner; held-out not used |
| Behavior-tree executive | **13/13 current qualification cases PASS**: 2/2 nominal real-model flows (`SUCCESS`, fresh `inside`/`left_of` verified) + 11/11 evaluation-only fault scenarios; 43 preserved attempt snapshots; one nominal pre-completion host-pause stop recovered by disclosed bounded explicit operator reset | Development seeds 1011/1012/1049; fault proxies/physical injection recorded separately; not a randomized nominal/fault population |
| Unified-system qualification | **PASS** on development seed 1012 (`basic_pick_place`, `eval_mode=false`): autonomous pick/place `SUCCESS`; independent fresh public scene-graph evaluation passed geometry/floor/`inside` checks without privileged ground truth; final safety `NOMINAL`, zero contact faults, zero operator resets; **461.5 s** episode / **404.9 s** CLI; clean runtime boundary | Single bounded unified qualification; prior host-stall attempts preserved; not a benchmark population |
| Process-isolated headless renderer | Child startup 0.601 s, 320×240 RGB-D frame 377.0 ms vs 378.1 ms direct; bit-exact RGB/depth and exact camera pose/calibration/timestamps; parent heartbeat max gap **0.0 s** vs 14.5 ms control; child RSS 474.4 MiB; 6 child threads on CPUs 1–7 with forced thread caps; `sim_node`-only probe max `/clock`/`/joint_states`/`/tf` gaps 32.1/32.0/32.4 ms, 14 frames at 2.068 Hz, zero failures; ROS renderer-`SIGKILL` isolation and explicit-reset recovery verified | Offline/ROS tests; default `simulation.rendering.backend: process`; live benchmark retry remains host-blocked |

### Benchmark status at a glance

| Profile / cohort | Status |
| --- | --- |
| Full-system Smoke 12 (`full_system_instruction_smoke_v1`, executed manifest `b4395f69…`) | **EXECUTED — host-stall-dominated:** 12/12 episodes terminal, 18 preserved attempts, 1/12 independent success from a pre-existing relation, 0 skill executions; not a reliability estimate |
| Corrected Smoke v2 (`full_system_instruction_smoke_v2`) | **BLOCKED / PARTIAL:** protocol validation passes; preserved executed manifest `0929837f…` recorded 3 `infrastructure_interruption` / 9 `not_run`; final refrozen manifest `e4c7ebd6…` has 0 attempts due host-resource gate |
| Consolidated 80-episode physical manipulation cohort (`physical_manipulation_consolidated_v2`, current hash `92014743…`) | **NOT RUN** |
| Deferred nominal population (20) and repeated fault population (33) | **NOT RUN** |
| Standard (50 held-out) and Extended (100 held-out) instruction profiles | **NOT RUN** (seeds `9001–9100` untouched) |
| Configured ablations (22 episodes) and held-out evaluation | **NOT RUN** |

Live benchmark retry prerequisites are environmental: a quieter host with
adequate free physical RAM (recommended ≥6–8 GiB free on a ≥32 GiB host, with
no heavy paging/commit pressure), quiet loaded scheduler canary (<0.25 s), and
verified thermal headroom. The validated CPU-only stack, process-isolated
renderer and evaluation pipeline are ready for that execution; no benchmark
result is claimed until episodes actually run.

## System architecture

The target architecture separates simulation, perception, scene understanding,
local symbolic planning/validation, skill execution, the behavior-tree
executive, and independent evaluation into dedicated ROS 2 packages and nodes:

```mermaid
flowchart TB
    NL[Natural-language instruction] --> LLM[Local LLM symbolic planner]
    LLM --> VAL[Deterministic schema and semantic validation]
    VAL --> BT[Behavior-tree executive]
    BT --> SK[Reusable manipulation skills]
    BT --> PER[Event-driven perception workers]
    PER --> SG[Structured spatial scene graph]
    SG --> BT
    SG --> PLAN[Motion planning\nMink IK + isolated scene + OMPL + TOPPRA]
    PLAN --> EXEC[Trajectory executor + safety monitor]
    EXEC --> SIM[sim_node: MuJoCo Franka Panda / ROS 2 Jazzy]
    SIM --> BT
    SIM -->|immutable snapshots| RENDER[Process-isolated headless renderer\nprivate model/mirror data/EGL context]
    RENDER -->|RGB-D frames| SIM
    SIM -. eval_mode only .-> EVAL[Independent evaluator]
```

Design decisions D1–D13 cover single live actuator ownership, simulation time,
event-driven perception, an isolated planning model, reusable skills,
deterministic ambiguity handling, privileged-state isolation, reactive behavior
trees, spatial/RGB-D conventions, inference isolation, minimal dependencies, and
process-isolated headless rendering (D13). See
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and
[docs/INTERFACES.md](docs/INTERFACES.md).

## Current capabilities

### Open-vocabulary visual perception

- **`perception_node` and `/perception/detect` (`embodied_perception`):**
  event-driven `DetectObjects` action server supporting `INVENTORY` discovery
  and `TARGETED` referring queries. Inference runs only on request; the node
  never runs foundation-model inference at camera frame rate. Requests select an
  exact buffered observation id or the latest committed synchronized RGB-D
  bundle, enforce freshness and reset-generation rules, and return
  schema-validated detection results with stage timings, model revisions,
  ambiguity metadata, structured failure codes, and optional on-demand debug
  images.
- **Pinned local pretrained models:** Grounding DINO Tiny
  (`IDEA-Research/grounding-dino-tiny`, revision
  `a2bb814dd30d776dcf7e30523b00659f4f141c71`) and SAM 2.1 Hiera Tiny
  (`facebook/sam2.1-hiera-tiny`, revision
  `de431c4043854a71d8101e17995dfe596bf101a5`) are loaded only from verified
  local snapshots (`local_files_only=true`, `trust_remote_code=false`). No
  training, fine-tuning, imitation learning, or demonstration collection is
  used. The CPU-only profile is validated; GPU profiles are defined but
  unverified and rejected at runtime. The checkpoint's `sam2_video` model-type
  warning from Transformers is observed and recorded while the verified
  single-image `Sam2Model`/`Sam2Processor` API produces valid masks.
- **Isolated inference worker lifecycle:** a dedicated spawned worker process
  owns the pipeline; models load lazily, remain resident across requests, and
  are released on shutdown. A bounded single-request policy rejects concurrent
  goals with `PERCEPTION_BUSY`. Cooperative cancellation is followed by a
  bounded terminate/restart grace; per-request timeouts discard late results
  and terminate the worker; worker startup failures and crashes produce
  structured errors and recover on subsequent requests. Physics, control,
  safety, cancellation, and e-stop run in separate processes/callback groups
  and remain responsive during inference.
- **Synchronized observation buffering:** RGB, metric `32FC1` depth, color/
  depth `CameraInfo`, simulation clock, and diagnostics are assembled into
  bounded, generation-aware observation bundles keyed by exact stamp and
  `reset_generation`; incompatible frames/dimensions and stale/reset-invalidated
  observations are rejected. Best-effort camera topics may require an evaluator
  client to retry observation capture; the perception node rejects missing
  bundles deterministically rather than substituting another frame.
- **Query and inventory processing:** normalized query parsing (max 128 queries,
  token limits, lowercase/trailing-punctuation policy, canonical phrase and
  synonym tables, explicit color terms), curated generic inventory prompt
  groups (`main` 15-term group, dedicated `cylinder` group, and `marked region`
  routed to the classical region backend), and batched Grounding DINO
  inference. Unsupported/absent queries produce no detections rather than
  invented objects.
- **Detection and mask postprocessing:** category-specific box thresholds,
  minimum/maximum box area checks, border-truncation flags, a conservative
  cylinder box-aspect guard, synonym/category-aware box and mask suppression
  with nested container/object preservation, targeted color-mismatch
  filtering, mask-inside-box/quality/area checks, and deterministic ambiguity
  metadata for multiple compatible candidates. Masks are encoded as
  row-major background-first RLE with width, height, counts, and foreground
  pixel counts; empty-mask failures are tracked explicitly.
- **Deterministic color classification:** mask-restricted RGB/HSV/Lab analysis
  with erosion, specular exclusion, hue-sector voting, mixed/achromatic
  handling for black/white/gray, palette-distance diagnostics, confidence,
  unknown/ambiguous labels, and configurable color thresholds.
- **Classical marked-region backend:** explicitly labeled HSV-based region
  detection for `marked region` / `target region` queries, separate from
  Grounding DINO and reported with `source="classical_region"` in results and
  evaluator metrics.
- **Evaluator-only instance masks:** in explicit `eval_mode=true` only,
  `GetGroundTruth` returns instance masks and visibility metadata rendered from
  the exact cached camera-frame snapshot (`stamp` + `reset_generation`);
  autonomous perception packages contain no privileged imports or `/sim_eval`
  references. `embodied_eval.perception_metrics` implements independent
  one-to-one Hungarian matching, category normalization/family compatibility,
  mask/box IoU, color accuracy, duplicate/suppression, visibility, ambiguity,
  and aggregate metrics including failed scenes in denominators.
- **Perception bringup:** `perception.launch.py` launches `sim_node`,
  `perception_node`, and optional motion services/safety monitor with
  `eval_mode=false` by default and explicit config/model-root/resource-profile
  arguments.
- **Quantitative perception validation:** frozen configuration and manifests,
  resumable bounded-batch ROS action runner, ROS-free equivalent pipeline
  runner, equivalence check, predefined targeted-query validation, concurrent
  motion/cancel/e-stop/monitor/stale/timeout/reset safety validation, and
  genuine public media generated from saved model outputs.

### RGB-D 3D scene understanding and spatial reasoning

- **`scene_node` and `/scene/*` ROS interfaces (`embodied_scene`):**
  event-driven `/scene/update` (`UpdateScene`) action that captures one
  synchronized RGB-D observation, requests `/perception/detect` for that exact
  observation ID, reconstructs the scene through a ROS-independent pipeline,
  updates persistent tracking, publishes `/scene/graph` (`SceneGraph`) and
  `/scene/markers` (`MarkerArray`), and serves `/scene/get_graph`
  (`GetSceneGraph`) plus `/scene/diagnostics`. Concurrent updates are rejected
  (`SCENE_BUSY`); cancellation, timeout, missing observations, perception
  failures, TF/joint unavailability, robot/camera motion during inference, and
  stale/reset-invalidated captures return structured statuses.
- **Calibrated RGB-D reconstruction and instance point clouds:** direct NumPy
  back-projection using synchronized `CameraInfo` and `32FC1` depth in the
  optical frame, mask-eroded per-instance point extraction, depth-discontinuity
  and radial outlier rejection, bounded voxel downsampling, 3D connected-
  component clustering, and world-frame points transformed with
  timestamp-correct TF.
- **Support and object geometry:** deterministic RANSAC table/support plane
  estimation with static table prior used only as a consistency check/bounded
  ROI, single-view geometry for boxes, blocks, containers, trays, cups,
  cylinders, spheres, capsules, and irregular objects, support-z alignment,
  hollow interior bottom/wall/rim estimation, explicit position/dimension
  uncertainty, geometry quality and partial-observation flags, symmetry-aware
  yaw observability, and structured geometry rejection reasons.
- **Semantic consistency and depth-derived unknown obstacles:** cross-label
  duplicate merging using mask/footprint/center/height evidence with nested
  container/object preservation, geometric-consistency rejection of implausible
  detections, and depth-residual clustering after semantic-mask removal and
  robot exclusion from timestamp-correct link TF poses. Unexplained visible
  occupancy becomes unlabeled `unknown_obstacle` nodes with conservative
  occlusion/uncertainty padding rather than invented semantic labels.
- **Persistent 3D tracking:** Hungarian association over 3D position,
  uncertainty gates, label/color/dimension compatibility, and footprint
  overlap; monotonic persistent IDs; `TENTATIVE`/`CONFIRMED`/`OCCLUDED`/`LOST`/
  `STALE` lifecycle; duplicate-observation merging; reset-generation
  invalidation without ID reuse; out-of-order rejection; uncertainty growth;
  damped visibility shifts rather than false motion; and explicit non-claims
  for visually identical exchanged objects.
- **Deterministic spatial reasoning and typed scene graph:** robot-base
  (`panda_link0`) frame convention (+x forward/away, +y left, +z up; in front
  of = closer to robot) for `left_of`/`right_of`, `in_front_of`/`behind`,
  `near`, `inside`, `on_top_of`, `supported_by`, `larger_than`/`smaller_than`,
  and `obstructing` with thresholds, evidence JSON, confidence, and
  `ASSERTED`/`UNCERTAIN`/`UNKNOWN` status. Pydantic-validated `SceneGraphModel`
  enforces finite values, unique node IDs, and valid relation endpoints;
  compact planner/LLM view and full graph JSON are returned without executable
  or actuator commands.
- **Planning freshness and collision conversion:** graphs are `CURRENT` within
  the short observation window and remain planning-usable as `STABLE_AGED` for
  CPU-only inference only when reset generation, robot joints (≤0.02 rad drift)
  and camera transform stayed stable within configured age limits; otherwise
  they are invalidated/non-usable. Collision payloads carry explicit
  `perception_estimate` provenance and padding, decompose hollow containers
  into bottom + walls (cups into bottom cylinder + wall boxes), use conservative
  OBBs for unknown obstacles, and are rejected by the motion service when
  marked `source_mode="offline_artifact_replay"`.
- **Evaluator and validation tooling:** independent evaluator-side localization,
  geometry, spatial-relation, and unknown-obstacle metrics computed from
  privileged ground truth only in `embodied_eval`; frozen calibration/final
  manifests and config hashes; resumable offline recorded-observation and live
  ROS perception-to-motion validation runners with preserved attempts,
  provenance verification, telemetry, and safety-trip recording; deterministic
  synthetic tracking fixtures; offline perception-derived planning study; and
  public media generated from genuine saved evidence.

**Validated scene-understanding results (development seeds, CPU-only):**
calibration on 3 compatible genuine observations matched 8/8 visible GT
instances with median XY error **4.00 mm**; final 40-scene offline evaluation
(reused provenance-verified recorded RGB-D, independent evaluator ground truth,
frozen config/manifest hashes) completed 40/40 scenes and matched 219/238 visible
physical GT instances (92.0%) with median XY error **4.04 mm** (target ≤10 mm),
mean 3.51 mm, p95 6.48 mm, max 31.82 mm (three >20 mm outliers investigated and
documented: thin capsule mislabeled as cylinder and narrow merged/partially
occluded cube footprints), height error median 0.030 mm, dimension error median
4.69/6.00 mm, footprint IoU mean 0.796, support accuracy 100%, 0 contradictory
spatial relations (97.2% conditional relation accuracy), 19/19 unmatched visible
GT covered by conservative depth-derived unknown obstacles (0 false unknown
nodes), and 10/10 obstacle-category GT collision-covered. Live validation on
**20 fresh ROS scenes** with real pinned models and `eval_mode=false` completed
**20/20** perception → scene graph → planning-scene update → RRT-Connect →
`FollowJointTrajectory` executions with **zero unintended contacts**, `NOMINAL`
safety, 20/20 stale-version and post-update obsolete-plan `SCENE_CHANGED`
rejections, and runtime absence of privileged interfaces; genuine three-update
live tracking preserved 3/3 IDs (stability 1.0, 0 duplicate tracks), and
deterministic synthetic tracking passed 10/10 scenarios.

### Kinematics, collision-aware motion planning, and safety supervision

- **Robot kinematics and Jacobians (`embodied_motion.kinematics`):** isolated
  pinned Menagerie Panda model with verified seven-joint ordering, position
  velocity/acceleration limits, TCP frame `panda_hand_tcp` (offset
  `0 0 0.1034 m` in `panda_hand`), forward kinematics returning position plus
  normalized quaternion/rotation matrix, and 6×7 world-frame translational and
  rotational TCP Jacobians verified against finite differences, including
  near-limit and near-singular configurations with explicit finite checks.
  Independent FK is also compared against legitimate simulator TF observations
  (`world`→`panda_hand_tcp`) in ROS integration validation.
- **Mink inverse kinematics (`embodied_motion.ik_solver`):** deterministic
  multi-restart Mink differential IK with DAQP, `FrameTask` on the actual hand
  frame transformed to the TCP target, `ConfigurationLimit`, `VelocityLimit`,
  `PostureTask`, optional self-collision avoidance limit, bounded iterations
  and wall-clock timeout, candidate ranking, independent FK residual
  evaluation, collision-valid candidate filtering, multiple returned
  candidates, and typed failure reasons (`INVALID_FRAME`, `INVALID_SEED`,
  `UNREACHABLE`, `TIMEOUT`, `COLLISION_INVALID`, etc.).
- **Collision-aware Cartesian paths (`embodied_motion.cartesian_path`):**
  straight-line TCP translation/orientation interpolation with sequential IK
  seeded from the previous solution, joint-limit and maximum-joint-step
  continuity checks, per-waypoint and per-segment collision validation,
  timeout, completion fraction, position/orientation deviation reporting, and
  explicit non-executable labels on incomplete/failed partial paths.
- **Isolated planning scene (`embodied_motion.planning_scene`):** owns its own
  MuJoCo `MjModel`/`MjData` built from the known Panda model and known static
  tabletop table geometry only; never touches live simulation state. Movable
  obstacles enter exclusively through typed explicit `CollisionObject` inputs
  (box, OBB, sphere, cylinder) with position/orientation, frame validation,
  padding/uncertainty, timestamp, provenance (`static_config`,
  `controlled_fixture`, `perception_estimate`, `carried_estimate`), and
  metadata. Add/update/remove/replace/clear, atomic validated updates, scene
  version tracking, reset generation tracking, and scene snapshots are
  supported. Rebuilding the isolated model on scene changes takes ~50 ms
  median (measured).
- **Collision checking (`embodied_motion.collision_checker`):** geometric
  distance queries via `mj_geomDistance` for robot self-collision (adjacent
  parent-child pairs excluded, never globally disabled), robot-table and
  robot-obstacle/static-environment collision, minimum clearance reporting,
  intermediate-state path interpolation validation, and collision-free path
  validation. Clearance thresholds are configurable (`environment 15 mm`,
  `self 8 mm`, `carried-environment 12 mm`, `carried-robot 8 mm`); carried
  geometry is attached only in the isolated planning model. Allowed-contact
  policies are narrowly scoped to explicit robot-link/geometry groups and
  object ids (for example finger-target contact only), removable via context
  manager, and never leak into subsequent planning requests. Discretized path
  validation is resolution-dependent rather than a continuous-collision proof.
- **Sampling-based planning (`embodied_motion.rrt_connect`):** genuine official
  OMPL 2.0.3 `RRTConnect` in 7-D joint space with verified bounds, conservative
  internal validity resolution derived from the project segment-validation
  step, validity callbacks backed by the isolated planning scene, shared
  planning deadline across IK goal candidates, optional deterministic
  shortcutting with independent post-validation, typed failures (`INVALID_START`,
  `INVALID_GOAL`, `START_IN_COLLISION`, `GOAL_IN_COLLISION`, `IK_FAILED`,
  `NO_PATH`, `TIMEOUT`, `SCENE_CHANGED`, `INVALID_PATH`, `BACKEND_ERROR`), and
  result metadata (backend, scene version, latency, path length, waypoints,
  validity-check count, minimum sampled clearance, IK candidates).
- **Direct-interpolation baseline (`embodied_motion.direct_interpolation`):**
  straight joint-space path using identical joint bounds, planning scene,
  collision policies, segment resolution, margins, goal requirements, and
  post-validation as RRT-Connect; rejects intermediate collisions explicitly.
- **TOPPRA trajectory timing (`embodied_motion.trajectory_timing`):** TOPPRA
  0.6.11 with `ParametrizeConstAccel`, `seidel` solver, conservative path
  spline resampling/retry and collision revalidation, velocity/acceleration/
  position limit enforcement, dense sampling, zero-length and duplicate
  handling, uniform conservative time scaling when discretized/spline or
  downstream-controller interpolation would approach limits, and post-timing
  validation. Output is a timed joint trajectory ordered with canonical ROS
  joint names, positions, velocities, accelerations, and timestamps.
- **Controller compatibility and trajectory validation:** the simulation arm
  controller now supports optional point velocities and performs cubic Hermite
  interpolation between waypoints; zero-velocity/smoothstep inputs reduce
  exactly to the original historical behavior. `TrajectoryValidator`
  independently validates joint ordering/dimensions/finite values, monotonic
  timestamps, positions/velocities/accelerations, start consistency, endpoint
  consistency, stale scene versions, reset generations, collision-free
  segments (including carried objects), and the actual controller-interpolated
  reference sampled at the configured control period.
- **ROS trajectory executor (`embodied_motion.trajectory_executor`):**
  reusable asynchronous `FollowJointTrajectory` action client that does not
  write live actuators; validates plans before sending, checks scene revision
  and reset generation freshness, monitors desired/actual feedback and
  tracking thresholds, requests tighter settling goal tolerance, bounds
  wall-clock and simulation-time watchdogs, supports cancellation and
  e-stop awareness, handles scenario-reset invalidation, and reports structured
  outcomes (`SUCCEEDED`, `GOAL_REJECTED`, `INVALID_TRAJECTORY`, `STALE_START`,
  `SCENE_CHANGED`, `TRACKING_ERROR`, `TIMEOUT`, `CANCELLED`, `ESTOPPED`,
  `COLLISION`, `RESET`, `SERVER_UNAVAILABLE`, `STATE_STALE`) with execution
  metrics.
- **Independent safety monitor (`embodied_motion.safety_monitor`,
  `safety_monitor_node`):** separate ROS process observing `/joint_states`,
  `/clock`, `/safety/status`, and `/diagnostics`; monitors joint position and
  velocity limits, non-finite/malformed/stale/missing joint states, clock
  stalls, unexpected contact/safety-status faults, controller/simulation fault
  diagnostics, and TCP workspace bounds with documented startup/reset grace,
  sustained-violation timing, warnings, latching, retry policy, and explicit
  reset recovery. Host scheduling gaps are diagnostic only and never refresh
  data or discount timers; duplicate/out-of-order joint or older safety/
  diagnostics messages are ignored, latch clearing requires a strictly newer
  explicit reset counter observed after the latch in a valid generation while
  `NOMINAL`, and guarded e-stop requests carry the observed reset counter so
  stale delayed requests cannot invalidate newer safety state. The simulator
  remains the authoritative latched safety owner; the monitor calls
  `/safety/trigger_estop` when required and publishes its own separate status/
  diagnostics topics without competing on `/safety/status`. The trajectory
  executor also requires fresh `NOMINAL` safety status before and during
  execution, cancelling with `STATE_STALE` when unavailable.
- **ROS motion services and bringup:** `motion_service_node` exposes
  `/motion/solve_ik`, `/motion/plan_joint_path`, and
  `/motion/update_planning_scene` as thin bounded-concurrency wrappers over the
  ROS-independent library with atomic scene updates, scene-version checks,
  structured failure reasons, and no privileged-service access.
  `motion.launch.py` launches `sim_node`, `safety_monitor_node`, and
  `motion_service_node` with `eval_mode=false` by default.
- **Quantitative validation and demonstrations:** frozen development-seed
  manifests, resumable bounded-batch simulator execution validation, direct
  vs OMPL comparison, carried-object physical transport fixture, independent
  monitor failure injection, resource/lifecycle measurements, feature-based
  media, and public technical documentation.

### Autonomous geometric manipulation skills

- **Reusable skill catalog (`embodied_skills`):** deterministic ROS-independent
  grasp synthesis and parameterized skills exposed through the thin
  `/skills/execute` (`ExecuteSkill`) action: `reach`, `grasp`, `pick`, `place`,
  `push`, `stack`, `release`, `retreat`, `move_to_perception_pose`, and
  `move_home`. `scripts/export_skill_catalog.py` deterministically exports
  `config/skill_catalog.yaml` from `config/skills.yaml` and the implemented
  registry; `--check` verifies the checked-in catalog.
- **Grasp and placement synthesis:** geometric candidates (top-down square,
  axis-aligned box, cylinder/sphere/elongated, and tall-object side grasps) are
  scored and filtered with deterministic IK, joint-limit, and isolated-scene
  collision checks. Placement plans support observed hollow containers, marked
  regions, support surfaces, two/three-block stacks, and relative relations
  (`left_of`, `right_of`, `in_front_of`, `behind`, `near`) with symmetry-aware
  yaw selection and bounded free-axis clearance offsets.
- **Holding, contact, and verification:** a holding state machine
  (`EMPTY`/`CANDIDATE`/`PROVISIONALLY_HELD`/`VERIFIED_HELD`/`UNCERTAIN`/
  `RELEASED`/`LOST`) monitors measured gripper width, closure effort/stall,
  lift height, and optional fresh targeted visual verification; deliberate
  low-effort closure is detected physically as `GRASP_SLIP` rather than
  reported as success. MuJoCo no-slip friction iterations keep otherwise
  stable carried grasps physically held under gravity without artificial soft
  contact creep; contact faults report the offending body pair and force.
  Carried/placed objects attach only in the isolated planning model (never in
  live MuJoCo physics), with narrow allowed-contact policies for intended
  gripper/object/support contacts and safe post-release retreat (including
  collision-checked support-adjacent retreat with only the narrow gripper links
  allowed near the released object and supporting block). Push retreats 0.15 m
  to clear conservative robot-exclusion volumes before fresh post-push
  observation; planned contacts remain collision-checked. Stack verification
  requires the relocated object to be freshly observed and, when the support
  is occluded by the stacked object, explicitly reuses the prior
  freshness-validated support geometry while asserting `on_top_of`/
  `supported_by` from reconstructed support-plane elevation and midpoint-grid
  footprint overlap (robust to sub-millimetre dimension estimation differences).
- **Scene integration:** skills resolve persistent scene-graph identities from
  `/scene/get_graph`, refresh through targeted `UpdateScene` requests with
  validated queries and relocation hints, reject stale/reset/version-mismatched
  or offline-replay graphs, and verify fresh post-placement/push observations.
  Scene tracking preserves persistent IDs across manipulation hints and prevents
  depth-only unknown-obstacle clusters from overwriting perceived semantic
  objects or observed container interiors.
- **Structured results and failure handling:** typed outcomes include `SUCCESS`,
  `NO_GRASP_FEASIBLE`, `GRASP_NO_CONTACT`, `GRASP_SLIP`, `MOTION_PLAN_FAILED`,
  `UNREACHABLE`, `COLLISION_EVENT`, `OBJECT_NOT_FOUND`, `OBJECT_MOVED`,
  `STALE_SCENE`, `PLACE_UNSTABLE`, `TIMEOUT`, `CANCELLED`, `ESTOPPED`, and
  structured parameter/verification codes. Results report holding state,
  declared/verified effects, stage timings, scene version/reset generation,
  optional JSONL traces, and details; one active skill is allowed at a time
  (`BUSY`) with cancellation, deadline, and e-stop handling.
- **ROS/tooling:** `skill_server_node` uses shared lightweight state
  subscriptions to avoid executor contention during planning/execution;
  high-rate state subscriptions in scene, perception, and motion nodes run on
  dedicated lightweight single-threaded I/O executors; `skills.launch.py`
  launches simulation, perception, scene, motion, safety, and skills with
  `eval_mode=false`; `scripts/demo_skills.py` provides a developer harness in
  controlled-fixture or full-ROS modes. Development-seed validation currently
  consists of a disclosed controlled physical fixture (non-autonomous), a
  fresh five-case perception-driven live pilot, and a bounded privileged
  runtime-qualification episode with evaluator-only physical checks. **Full
  live-perception family validation has not yet been completed** (>=30
  container pick/place episodes covering cubes and cylinders, >=10 relative
  placement, >=10 two-block stacks, >=10 three-block stacks, >=10 marked-region
  pushes, and genuine physical slip detection); the five-case pilot and
  single-episode qualification are preliminary evidence and do not satisfy
  those family counts, while the frozen 80-episode manifest/runner is ready. Controlled
  fixture results (frozen manifest, 80 episodes): **76/80 succeeded (95.0%)**
  with all family thresholds met — container pick/place 29/30 (96.7%),
  relative placement 10/10 (100%), two-block stack 10/10 (100%), three-block
  stack 10/10 (100%), marked-region push 8/10 (80%), low-effort slip stress
  9/10 (90%) — and all 80 episodes ended `NOMINAL` with zero safety faults;
  failed episodes retain typed outcomes and preserved attempts. These are
  component validations, not full-system benchmarks. Live pilot and runtime
  reliability details are recorded below and in
  [docs/TESTING.md](docs/TESTING.md).

### Local LLM symbolic task planning and deterministic validation

- **`task_planner_node` and `/planner/plan_task` (`embodied_task_planning`):**
  a thin ROS 2 action server over a ROS-independent planning core supporting
  `PLAN`, `REPAIR`, and `EXTRACT_QUERIES` modes. Results carry an explicit
  outcome (`PLAN`, `NEEDS_CLARIFICATION`, `PERCEPTION_NEEDED`, `INFEASIBLE`,
  `PLANNING_FAILED`, `CANCELLED`, or `ERROR` for busy rejection), schema-
  validated JSON, typed validation report, model identity/digest, timing,
  trace ID, and non-executable symbolic plan steps only. The node has no
  skills/motion/actuator clients and no privileged interfaces.
- **Deterministic grounding and ambiguity guards:** instruction analysis parses
  supported referring expressions (category/color/size, spatial relations,
  quantifiers, exceptions, protected objects, obstruction targets, containers,
  marked regions, relative placement, support stacks, size-ordered stack/arrange
  sequences, preservation constraints) and resolves them against exact observed
  scene-graph identities. Deterministic guards decide clarification, targeted
  perception queries, impossible geometry, contradictory constraints, unsafe or
  unsupported requests (including prompt-injection/shell/joint commands), and
  holding preconditions before any model call; these outcomes are authoritative
  and contain no executable steps. The model is consulted only for grounded,
  coarsely feasible `PLAN` requests.
- **Strict schema-constrained local generation:** strict Pydantic v2 schemas
  (`extra="forbid"`, discriminated step/destination/constraint unions, finite
  pose validation) expose only catalog skill names and a strict planner subset
  of catalog parameters to the local model; raw poses/coordinates, `reach`, and
  `table_pose` are excluded from the model schema, and per-request schemas
  restrict allowed skills/destination kinds. The local loopback Ollama client
  (`config/planning.yaml`, selected `qwen2.5:1.5b-instruct` with digest
  verification, `think:false`, deterministic seed/temperature, bounded tokens/
  timeout/retries) emits JSON only; non-loopback endpoints and digest
  mismatches are rejected. Any executable code, shell text, raw command,
  non-catalog skill, unknown object ID, precondition violation, wrong goal/
  constraint, or geometric infeasibility is rejected deterministically.
- **Symbolic validation and bounded repair:** a deterministic symbolic state/
  simulator checks gripper preconditions, holding/placement effects, container/
  region/support/relative geometry, stacking order/footprint overlap, protected
  objects, exact goals/constraints, and reach/capacity limits. Invalid output is
  never accepted; up to two bounded repairs use compact exact-grounded
  requirements and schema-valid step patterns while preserving every raw attempt
  and validation error in traces/evaluation artifacts.
- **ROS integration and lifecycle:** the node subscribes to `/scene/graph` and
  can fetch `/scene/get_graph`; prechecks reject stale/unusable/mismatched
  scenes before generation, and published scene changes during inference cause
  a late plan to be rejected with `SCENE_CHANGED`. One active request is allowed
  (`BUSY`); cancellation aborts the in-flight local HTTP socket and discards
  late responses; deadlines return `REQUEST_TIMEOUT`; `model`/`expected_digest`/
  endpoint/timeout parameters are configurable via `planning.launch.py`.
  `scripts/validation/planning_validation.py` freezes and runs the calibration
  and final 46-case/20-family development evaluation sets with resumable case
  records and preserved attempts; `scripts/validation/planning_ros_validation.py`
  exercises real-model success, busy, stale/scene-change rejection, cancellation,
  timeout, unavailable server/model, and runtime interface boundaries; an
  independent evaluator (`embodied_eval.planning_metrics`) scores outcomes
  independently of the planner and never feeds autonomous planning.
- **Frozen results and limits:** the selected `qwen2.5:1.5b-instruct` achieved
  **43/46 (93.5%)** semantically appropriate frozen outcomes (feasible plans
  25/28; first-attempt semantic valid 28.6%; after <=2 repairs 89.3%);
  comparison `qwen3:1.7b` achieved 46/46 (100.0%) on the same frozen manifest.
  `qwen3:1.7b` achieved higher outcome accuracy but higher mean wall latency
  (37.5 s vs 31.3 s) and much higher peak Ollama RSS (6138 MiB vs 2537 MiB;
  min system available 2038 MiB vs 5148 MiB); the selected default remains the
  lower-resource-footprint model that comfortably exceeds the 70% threshold.
  Failed cases/attempts and `qwen3:4b` calibration evidence are preserved. The
  real-model ROS validation suite passed all checks (plan success, busy,
  stale/scene-change, cancellation, timeout, unavailable server/model,
  deterministic guards, runtime boundary).

### Reactive behavior-tree executive and bounded recovery

- **`executive_node` and `/executive/execute_instruction` (`embodied_executive`):**
  a ROS-independent `py_trees` behavior-tree core with thin non-blocking ROS 2
  adapters; because `py_trees_ros` is not installed, custom asynchronous
  `rclpy` adapters poll action/service futures without blocking physics,
  safety, cancellation or deadlines. The action returns structured outcomes
  (`SUCCESS`, `NEEDS_CLARIFICATION`, `INFEASIBLE`, `PERCEPTION_NEEDED`,
  `FAILED`, `TIMEOUT`, `CANCELLED`, `ESTOPPED`, `SCENE_CHANGED`), validated plan
  and step records, recovery summary, independent goal verification, safety
  outcome (including actual holding state and safe-termination result), measured
  timings/counters/cancellation metrics, trace ID/path and error code. Also
  exposed: `/bt/snapshot` (`GetBehaviorTreeSnapshot` read-only tree text/JSON and
  public bounded context summary), `/executive/status` (`TaskStatus`), and a
  read-only `/skills/get_state` (`GetSkillState`) service on `skill_server_node`
  for holding/scene reconciliation.
- **Deterministic tree construction and runtime revalidation:** the tree is
  built from one independently validated `PLAN` requested directly (the
  planner runs its authoritative deterministic clarification/perception/
  infeasibility guards on that response; standalone `EXTRACT_QUERIES` remains
  supported by `/planner/plan_task`). CPU-only execution defaults to
  proprioceptive pick verification (`held_grasp_visual_verification: false`)
  with fresh mandatory placement/final verification. Each step subtree
  checks fresh `NOMINAL` simulator and independent-monitor safety, preconditions,
  scene freshness/planning usability/reset generation (reusing usable current
  observations or requesting bounded targeted/inventory re-observation),
  runtime deterministic step validation (catalog, parameters, observed object
  existence/geometry/reachability, holding consistency, protected-object drift
  and preserved constraints), dispatches the existing catalog skill through
  `/skills/execute`, verifies postconditions from fresh observations without
  blindly repeating a completed physical skill, and records execution context.
  A root `py_trees` parallel supervisor guard reacts to cancellation,
  wall/simulation deadlines, safety degradation/staleness and reset-generation
  inconsistency, cancelling active goals and invalidating late results by token.
- **Bounded recovery policy engine:** configured failure-to-action chains with
  global wall/simulation deadlines and budgets that persist across tree
  rebuilds: bounded retries, targeted/inventory scene refresh, alternative grasp
  candidates, motion replanning, high-level symbolic `REPAIR` re-planning (using
  the original instruction, current observed scene/holding state, completed
  steps, remaining plan, structured failure context, preserved goals and
  constraints; repaired plans are independently revalidated and never repeat
  completed physical steps), clarification propagation, explicitly authorized
  safe-termination gates, or explicit structured failure. Fatal safety outcomes
  (`COLLISION_EVENT`, `ESTOPPED`, `SAFETY_NOT_NOMINAL`, `SAFETY_STALE`,
  `CANCELLED`, `RESET_INVALIDATED`) attempt no automatic motion recovery;
  emergency stops are never auto-cleared. Safe termination dispatches a
  configured retreat only when fresh safety/monitor statuses permit motion, no
  e-stop is latched, a usable planning scene and budget remain, holding policy
  is satisfied, and the existing deterministic skill/motion pipeline validates
  the motion; otherwise it stops and reports actual holding state.
- **Independent verification and explicit ablations:** final success requires
  fresh perception-derived scene geometry and reconciled holding state to
  satisfy the original goal predicates and constraints; unavailable or
  carried-over observations remain uncertain and `do_not_move` is never claimed
  from unobserved stationarity. `recovery_enabled=false` disables recovery
  chains while retaining mandatory safety; `closed_loop_verification=false`
  skips optional postcondition/final verification and returns an explicitly
  labeled `SKIPPED_UNVERIFIED` result; `validator_enabled=false` is rejected.
- **Tracing and snapshots:** per-task namespaced blackboards, JSONL event traces
  with node path/status/skill/outcome/scene version/reset generation/recovery/
  retry/budget/validation/safety/goal-verification fields, text/JSON tree
  snapshots, plan/step/recovery snapshots and result artifacts; `/bt/snapshot`
  exposes read-only tree/context views.
- **Evaluation-only fault injection:** `embodied_eval.fault_injection` provides
  separate-process transport proxies (temporary `DetectObjects` failure,
  corrupted `PlanTask` response preserving outer success claims, stale/obstacle-
  mutated `GetSceneGraph` responses), recording/spec helpers, and a client for
  the eval_mode-only `/sim_eval/inject_fault` simulator service (physical object
  displacement, velocity disturbance, temporary controlled gripper release).
  Injection metadata is recorded separately in evaluator JSONL files;
  autonomous packages infer failures only from ordinary outcomes/observations,
  never import `embodied_eval`, and never call `/sim_eval/*`.
- **Validation:** deterministic core, fault-injection metadata and static
  boundary tests, mock-ROS integration tests, and a resumable live qualification
  runner (`scripts/validation/executive_qualification.py`) covering genuine
  nominal real-model execution and bounded evaluation-only fault scenarios;
  measured bounded live outcomes and limitations are reported in
  [docs/TESTING.md](docs/TESTING.md) and [docs/BENCHMARKS.md](docs/BENCHMARKS.md).
  Full randomized nominal populations and repeated fault-family statistics
  remain deferred to the integrated evaluation milestone.

### Unified full-system bringup, instruction CLI and benchmark infrastructure

- **Unified bringup (`embodied_bringup/system.launch.py`):** starts the complete
  stack in one reproducible launch — `sim_node`, independent
  `safety_monitor_node`, `motion_service_node`, `perception_node`, `scene_node`,
  `skill_server_node`, `task_planner_node`, `executive_node` and the
  `system_readiness_probe` node — with optional RViz. Defaults are CPU-only and
  safe: `eval_mode=false` (privileged `/sim_eval/*` services and fault proxies
  are absent), `camera_rate=0.25`, `resource_profile=cpu_only`,
  `planner_model=qwen2.5:1.5b-instruct`, bounded planner/perception/scene
  timeouts, `auxiliary_nice=10`, `held_grasp_visual_verification=config`
  (config default false for CPU-only proprioceptive verification), and
  `planner_keep_alive=0s` immediate model unload behavior. On hosts with at
  least eight logical CPUs, auxiliary nodes are pinned away from the reserved
  safety CPU (`auxiliary_cpus=auto`; explicit CPU or disabled placement via
  `safety_core_placement`) and run with lower priority. All configuration
  resolves from the installed `embodied_bringup` package share (`config/`
  including `profiles/` and `scenarios/`), not from a source checkout. The
  readiness probe waits for all required action/service interfaces,
  safety/monitor nominal status and joint-state liveness before latching
  `/system/ready`, logs structured blocking reasons and latched safety details,
  and distinguishes safety latches from readiness timeouts.
- **User-facing instruction CLI (`scripts/instruction_cli.py`):** waits for
  readiness, submits one natural-language instruction through
  `/executive/execute_instruction`, streams progress, prints structured
  outcomes (including clarification, infeasible/perception-needed, safety and
  goal-verification fields), supports `--json`, `--save-result`, bounded
  `--timeout` (default/max 1500 s matching the committed executive budget),
  trace ID/path output and SIGINT cancellation, and returns distinct exit codes
  (0 success, 2 clarification, 3 infeasible, 4 perception-needed, 5 failed,
  6 timeout, 7 cancelled, 8 e-stopped, 9 scene changed, 10 readiness/error,
  64 usage). It exposes no flags to disable validation, safety monitoring,
  collision checking or the privileged boundary and never executes
  model-generated code/commands.
- **Versioned benchmark manifests and protocol:** strict schema/hash validation
  in `embodied_eval.benchmark_manifest` and frozen manifests under
  `benchmarks/manifests/` covering the consolidated 80-episode physical
  manipulation successor (preserving the earlier frozen manifest/hash
  `a306bdac…` untouched), full-system natural-language instruction profiles
  (Smoke 12 development episodes, Standard 50 held-out episodes, Extended 100
  held-out episodes across 11 instruction families), 20 deferred nominal
  instructions, 33 repeated evaluation-only fault scenarios (11 scenarios × 3)
  and validated ablation configurations (recovery, closed-loop verification,
  non-executing plan-validation boundary, evaluator-only privileged oracle
  localization, motion-planning backend, development vs held-out arrangements).
  Validation rejects duplicate IDs, missing fields, split/seed overlaps,
  invalid family/profile relationships, tampered hashes and held-out use in
  development mode.
- **Resumable bounded benchmark runner (`scripts/validation/system_benchmark_runner.py`):**
  selects by suite/profile/family/episode, enforces bounded batches (1–3,
  default 1), supports `--dry-run`, `--list-pending`, `--resume`/`--no-resume`,
  explicit `--retry-failed`/`--force`, unique non-overwriting attempt records
  and run directories, manifest/software/config compatibility checks on resume,
  immediate checkpointing and aggregate first-attempt/retry/final accounting.
  Live episodes use the unified launch and instruction CLI; host preflight
  (RAM/swap/load/runqueue/pressure, stray processes, Ollama placement/digest,
  thermal availability and scheduler canary) blocks clearly overloaded hosts,
  and runtime tuning is explicit (`--auxiliary-cpus`, `--safety-core-placement`,
  `--ollama-cpus`, `--ollama-nice`). The runner records structured readiness/
  host-stall failure categories and scheduler-gap evidence, supports explicit
  `--force` requalification while preserving older attempts, and never
  performs operator e-stop resets itself (the bounded qualification wrapper is
  the only path for an explicit startup-only reset before instruction
  submission, recorded with preconditions).
- **Independent system-level evaluator (`embodied_eval.system_metrics`):**
  supports evaluator-only snapshots (`eval_mode=true`) and a public
  `public_scene_graph_fresh_observation` mode for `eval_mode=false` (fresh
  post-instruction public scene graph plus geometry/inside-relation checks, no
  privileged interfaces or ground truth). It separates autonomous goal
  verification/claimed success from independent physical task success,
  distinguishes valid safe rejection/failure from task success, computes
  explicit-denominator rates (task success, first-attempt vs retry, conditional
  grasp/lift/transport/placement/stacking/push/constraint metrics,
  valid-plan/repair, motion planning/execution, recovery, collision/contact,
  constraint violations, latencies, resources and held-out splits) and reports
  unexecuted metrics as null/NOT_RUN rather than fabricating results.
- **Bounded runtime audit and qualification:** the unified default bringup
  startup audit passed with all nine nodes, `/system/ready`, `NOMINAL`
  simulator/monitor status, no privileged services/topics or autonomous
  privileged clients and clean shutdown without orphan processes. Bounded live
  end-to-end instruction qualification passed on development seed 1012
  (`basic_pick_place`, `eval_mode=false`, real local `qwen2.5:1.5b-instruct`,
  fresh public scene-graph independent evaluation of container containment and
  `inside` relation, final safety `NOMINAL`, clean shutdown, no operator
  resets; 461.5 s episode, 404.9 s CLI). Prior attempts preserved under
  `artifacts/system_integration/qualification/` document startup host-pause
  readiness timeouts and one safe host-pause `ESTOPPED` stop; a noisy host
  window was blocked by preflight before launching. All benchmark
  profiles. The frozen full-system Smoke 12 profile was executed in bounded
  one-episode batches (18 preserved attempts: 12 first attempts plus six
  one-time pre-instruction retries; 12/12 terminal records; 1 independent task
  success [seed 1002 pre-existing relation discrepancy], 7 failed, 3 error, 1
  safety_stopped; 0 skill executions; host-pause failures documented and no
  thresholds weakened). The consolidated 80-episode cohort, deferred nominal
  20, deferred fault 33, Standard 50, Extended 100, ablations and held-out
  evaluations remain **NOT RUN**.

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
  dimensions, finite positions/velocities/accelerations, timestamps, start
  state, joint limits, and velocity/acceleration bounds; interpolates between
  waypoints with cubic Hermite segments using optional point velocities
  (zero-velocity points reduce exactly to the historical zero-velocity
  smoothstep policy); publishes desired/actual/error feedback; monitors path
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
  disabled. Headless rendering runs by default in a dedicated spawned process
  (`simulation.rendering.backend: process`) that owns a private MuJoCo model,
  mirror `MjData` and EGL context; the parent exchanges immutable value-copied
  snapshots, uses latest-frame-only bounded scheduling, drops stale reset-
  generation/scenario frames, reloads the model in the same renderer process on
  scenario reset, bounds startup/shutdown/crash handling without an auto-restart
  loop, and exposes renderer diagnostics. Renderer threads are pinned away from
  the reserved safety CPU with forced `LP_NUM_THREADS=2` and single-thread
  math/vision caps so physics and safety callbacks never wait on rendering.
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
  definitions, and planned ablations. The frozen Smoke 12 profile was executed
  in bounded batches (host-stall-dominated; 18 attempts, 12/12 terminal, 1
  independent success with pre-existing relation caveat, 0 skill executions;
  see [docs/BENCHMARKS.md](docs/BENCHMARKS.md)); all larger benchmark suites and
  held-out evaluation remain **NOT RUN**.
- **Dependency and functional validation:** genuine CPU-only checks for ROS 2
  integration, MuJoCo + Franka Panda simulation and offscreen RGB-D rendering,
  Mink IK, OMPL RRT-Connect, Grounding DINO Tiny + SAM 2.1 Hiera Tiny inference,
  Open3D RGB-D reconstruction, local Ollama structured output, py_trees
  behavior trees, and TOPPRA time parameterization.

**Not yet executed:** consolidated 80-episode manipulation cohort, deferred
nominal/fault populations, Standard/Extended held-out profiles, ablations, and
held-out evaluation. The full-system Smoke 12 profile was executed under the
frozen manifest and aggregated with all outcomes preserved (host-stall-limited:
18 attempts, 12/12 terminal, 1 independent task success with pre-existing
relation caveat, 0 skill executions; see [docs/BENCHMARKS.md](docs/BENCHMARKS.md)).
Bounded end-to-end live instruction qualification passed on development seed
1012 with `eval_mode=false` and independent public scene-graph evaluation
(prior host-stall attempts preserved). Perception, scene understanding, local symbolic
planning (`embodied_task_planning`), behavior-tree execution/recovery
(`embodied_executive`), motion planning, geometric manipulation skills, the
unified full-system bringup, readiness probe, instruction CLI, versioned
benchmark manifests, resumable bounded runner and independent system evaluator
are implemented and validated as components/unit/integration checks and bounded
startup/runtime audits (including live perception → scene graph → collision
payload → motion execution, fresh perception-driven skill execution through
`/skills/execute`, deterministic-grounding + schema-constrained local planning
with independent evaluation through `/planner/plan_task`, and behavior-tree
execution with bounded recovery/verification through
`/executive/execute_instruction`). Full live-perception manipulation validation
across the required 80-episode family manifest remains outstanding; the bounded
live runtime-qualification workload (including evaluator-only physical checks,
focused cancellation/e-stop/stale-fault tests) has passed locally and the
resumable full-family runner and consolidated successor manifest are ready.
Motion planning consumes explicit collision payloads from live scene updates
or controlled fixtures.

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
| Local LLM | Ollama + compact Qwen model (local loopback) | Ollama 0.40.22; selected `qwen2.5:1.5b-instruct` Q4_K_M (`65ec0654…`), compared with `qwen3:1.7b` Q4_K_M (`8f68893c…`); `qwen3:4b` calibration only |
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
│   ├── motion.yaml, safety.yaml    # motion-planning and independent safety configuration
│   ├── perception.yaml             # perception thresholds, prompts, colors, regions, worker/observation config
│   ├── scene.yaml                  # RGB-D geometry, freshness, unknown obstacles, tracking, spatial relations, collision config
│   ├── skills.yaml                 # manipulation-skill frames, poses, grasp/place/push/holding/verification/trace config
│   ├── skill_catalog.yaml          # deterministic catalog generated from implemented skills
│   ├── planning.yaml               # local LLM endpoint/model/digest, prompt/schema limits, repair/trace/node config
│   ├── executive.yaml              # behavior-tree executive interfaces, deadlines/budgets, recovery chains, verification, safe termination, tracing
│   ├── profiles/{cpu_only,gpu_split,gpu_full}.yaml
│   └── scenarios/                  # development, showcase, calibration, validation scenes
├── scripts/
│   ├── audit_env.sh, setup_env.sh, env.sh
│   ├── fetch_assets.sh, download_models.sh, run_tests.sh
│   ├── validate_grasp_physics.py   # resumable controlled contact-physics runner
│   ├── motion_planning_validation.py # frozen-manifest IK/planning/execution/safety/resource runner
│   ├── generate_motion_demos.py    # motion-planning demonstrations and public media
│   ├── generate_perception_demos.py # perception public media from genuine saved model outputs
│   ├── generate_scene_demos.py     # scene-understanding public media from genuine saved evidence
│   ├── export_skill_catalog.py     # deterministic skill catalog exporter/check
│   ├── demo_skills.py              # developer harness (controlled fixture or full ROS stack)
│   ├── generate_planning_demos.py  # planning evaluation figure from saved frozen-set summaries
│   ├── validation/                 # validation/qualification runner scripts, benchmark manifest builder, unified-system audit
│   ├── instruction_cli.py          # user-facing natural-language instruction CLI with readiness/cancellation/JSON/exit codes
│   ├── measure_sim_performance.py  # simulation/rendering/controller measurements
│   ├── generate_simulation_demos.py
│   └── smoke/                      # dependency validation scripts + scene fixture
├── src/
│   ├── embodied_interfaces/        # ament_cmake + rosidl (compiled custom msg/srv/action definitions)
│   ├── embodied_sim/               # implemented simulation core + ROS sim_node
│   ├── embodied_motion/            # implemented kinematics, IK, planning, timing, safety, ROS nodes
│   ├── embodied_perception/        # implemented perception pipeline, inference worker, ROS perception_node
│   ├── embodied_scene/             # implemented RGB-D scene pipeline, tracking, spatial relations, scene_node
│   ├── embodied_skills/            # implemented grasp/placement synthesis, reusable skills, /skills/execute server
│   ├── embodied_task_planning/     # implemented symbolic grounding, local LLM client, schemas, validator, repair, task_planner_node
│   ├── embodied_executive/         # implemented py_trees behavior-tree core, recovery/goal verification/trace, thin ROS executive_node
│   ├── embodied_bringup/           # unified system.launch.py, subsystem launches, installed config, readiness probe, RViz, env_probe
│   └── embodied_eval/              # hashing, traces, evaluator client, benchmark manifest validation, system/component metrics, fault injection
├── tests/                          # unit, architecture, integration, sim, render, models suites
├── benchmarks/                     # splits, profiles, instruction families, versioned frozen manifests (Smoke executed; others NOT RUN)
├── docs/                           # architecture, setup, interfaces, testing, etc.
│   └── media/                      # genuine simulation, motion, perception, and scene-understanding media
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
- Local Ollama installation without sudo, compact model retrieval/digest checks,
  and local symbolic-planning model selection are documented in
  [docs/SETUP.md](docs/SETUP.md).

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
path, and `viewer:=true` logs a warning while continuing headless. The committed
`config/simulation.yaml` sets `simulation.rendering.backend: process`,
`latest_frame_only: true`, `startup_timeout_s: 60.0` and
`shutdown_timeout_s: 5.0`; configuration validation rejects the legacy
in-process thread backend and non-positive timeouts.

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

Launch the simulation with the motion services and independent safety monitor
(`eval_mode` defaults to `false`):

```bash
source scripts/env.sh

ros2 launch embodied_bringup motion.launch.py \
    scenario:=basic_pick_place \
    seed:=1001 \
    headless:=true \
    eval_mode:=false \
    rtf:=1.0 \
    camera_rate:=0.0
```

The motion services are `/motion/solve_ik`, `/motion/plan_joint_path`, and
`/motion/update_planning_scene`. Planning scenes use only explicit collision
objects supplied through the scene-update service; the motion node never reads
privileged simulator ground truth. Example service calls:

```bash
ros2 service list | grep /motion/
ros2 service type /motion/plan_joint_path
ros2 service call /motion/update_planning_scene embodied_interfaces/srv/UpdatePlanningScene \
  "{scene_graph_json: '{\"objects\": [{\"object_id\": \"obstacle_0\", \"geometry_type\": \"box\", \"position_m\": [0.50, 0.0, 0.34], \"size_m\": [0.04, 0.04, 0.16], \"source\": \"controlled_fixture\"}]}', remove_missing: false}"
```

Launch the simulation with event-driven open-vocabulary perception
(`eval_mode` defaults to `false`, so no privileged service is created):

```bash
source scripts/env.sh

ros2 launch embodied_bringup perception.launch.py \
    scenario:=basic_pick_place \
    seed:=1001 \
    headless:=true \
    viewer:=false \
    eval_mode:=false \
    camera_rate:=1.0 \
    resource_profile:=cpu_only \
    debug_image:=false \
    include_motion:=false
```

The action `/perception/detect` accepts `INVENTORY` or `TARGETED` goals with
optional exact `observation_id`, query list, per-request timeout, resource
profile, and on-demand debug image flag. Example targeted request:

```bash
ros2 action send_goal /perception/detect embodied_interfaces/action/DetectObjects \
  "{mode: 'TARGETED', queries: ['red cube', 'blue container'], observation_id: '', timeout_sec: 180.0, resource_profile: 'cpu_only', return_debug_image: true}"
```

Perception validation and demonstration tooling writes evidence under the
gitignored `artifacts/perception/` tree:

```bash
source scripts/env.sh
python3 scripts/validation/perception_validation.py manifest
python3 scripts/validation/perception_validation.py freeze
python3 scripts/validation/perception_validation.py run-ros-free --split calibration --max-scenes 2
python3 scripts/validation/perception_validation.py run-ros --split final --max-scenes 4
python3 scripts/validation/perception_validation.py summarize --split final --mode ros
python3 scripts/validation/perception_equivalence_check.py --max-scenes 1
python3 scripts/validation/perception_targeted_validation.py --max-requests 2
python3 scripts/validation/perception_safety_validation.py
python3 scripts/generate_perception_demos.py
```

`perception_validation.py` writes deterministic calibration and final manifests
(development seeds only; held-out seeds 9001–9100 untouched), freezes
configuration/model hashes, and resumes bounded batches by skipping completed
scenes. The final frozen evaluation uses 40 development scenes with independent
evaluator masks rendered from the exact camera-frame snapshot; the ROS-free
runner uses the identical pinned models/configuration for bounded debugging and
equivalence checks. `perception_safety_validation.py` runs real pinned-model
inference while exercising concurrent motion, cancellation, e-stop, an isolated
synthetic-monitor injection fixture, stale observation rejection, timeout
termination, reset invalidation, and process-memory snapshots.

Motion-planning validation and demonstration scripts write evidence under the
gitignored `artifacts/motion_planning/` tree:

```bash
source scripts/env.sh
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

Launch the simulation with event-driven perception, scene understanding, and
optional collision-aware motion services (`eval_mode` defaults to `false`):

```bash
source scripts/env.sh

ros2 launch embodied_bringup scene.launch.py \
    scenario:=basic_pick_place \
    seed:=1011 \
    headless:=true \
    viewer:=false \
    eval_mode:=false \
    camera_rate:=1.0 \
    resource_profile:=cpu_only \
    perception_timeout:=300.0 \
    scene_timeout:=300.0 \
    observation_wait_timeout:=25.0 \
    include_motion:=true \
    include_scene:=true \
    rviz:=false
```

`/scene/update` runs one event-driven perception request for a synchronized
observation and returns a typed graph, full graph JSON, compact planner view,
collision payload, and metadata. Example requests and queries:

```bash
ros2 action send_goal /scene/update embodied_interfaces/action/UpdateScene \
  "{reason: 'inspect tabletop', force_refresh: true}"
ros2 service call /scene/get_graph embodied_interfaces/srv/GetSceneGraph \
  "{request_id: 'query-1', require_planning_usable: true}"
ros2 topic echo --once /scene/graph
ros2 topic echo --once /scene/diagnostics
```

The returned `collision_scene_json` is accepted directly as
`scene_graph_json` by `/motion/update_planning_scene`; live motion requests
with an `expected_scene_version` are rejected with `SCENE_CHANGED` after any
planning-scene update, and offline artifact-replay payloads are rejected by
the motion service as non-authoritative. Scene validation and demonstration
tooling writes evidence under the gitignored `artifacts/scene_understanding/`
tree:

```bash
source scripts/env.sh
python3 scripts/validation/scene_validation.py manifest
python3 scripts/validation/scene_validation.py freeze
python3 scripts/validation/scene_validation.py evaluate-offline --split calibration
python3 scripts/validation/scene_validation.py evaluate-offline --split final --max-scenes 4 --save-cloud-seeds 1014
python3 scripts/validation/scene_validation.py summarize --split final
python3 scripts/validation/scene_tracking_validation.py
python3 scripts/validation/scene_motion_study.py
python3 scripts/validation/scene_live_validation.py --max-cases 4
python3 scripts/validation/scene_live_validation.py --tracking-sequence
python3 scripts/generate_scene_demos.py

# Behavior-tree executive tests and bounded live qualification
pytest -m unit tests/test_executive_core.py tests/test_eval_fault_injection.py
pytest -m architecture tests/architecture/test_executive_boundaries.py
pytest -m "integration and not render" tests/test_ros_executive_integration.py
python3 scripts/validation/executive_qualification.py preflight
python3 scripts/validation/executive_qualification.py list-cases
# nominal --case <id>, fault --case <id>, summarize (see docs/TESTING.md)

# Local symbolic-planning validation and demonstration
python3 scripts/validation/planning_validation.py verify-manifest
python3 scripts/validation/planning_validation.py run --split calibration --model qwen2.5:1.5b-instruct --expected-digest 65ec06548149b04c096a120e4a6da9d4017ea809c91734ea5631e89f96ddc57b --keep-alive 10m --unload
python3 scripts/validation/planning_validation.py run --split final --model qwen2.5:1.5b-instruct --expected-digest 65ec06548149b04c096a120e4a6da9d4017ea809c91734ea5631e89f96ddc57b --keep-alive 10m --unload
python3 scripts/validation/planning_validation.py summarize --model qwen2.5:1.5b-instruct --split final
python3 scripts/validation/planning_ros_validation.py
python3 scripts/generate_planning_demos.py
```

Launch the complete simulation, perception, scene, motion, safety, and
manipulation-skill stack (`eval_mode` defaults to `false`):

```bash
source scripts/env.sh

ros2 launch embodied_bringup skills.launch.py \
    scenario:=basic_pick_place \
    seed:=1011 \
    headless:=true \
    viewer:=false \
    eval_mode:=false \
    camera_rate:=1.0 \
    resource_profile:=cpu_only \
    perception_timeout:=360.0 \
    scene_timeout:=360.0 \
    observation_wait_timeout:=25.0 \
    enable_trace:=true \
    rviz:=false
```

The `/skills/execute` (`ExecuteSkill` action) accepts catalog-only skill names
(`reach`, `grasp`, `pick`, `place`, `push`, `stack`, `release`, `retreat`,
`move_to_perception_pose`, `move_home`), scene-graph object/reference IDs,
optional placement relation/pose, and JSON parameters. Results include typed
`outcome`, `holding_state_json`, `effects_json`, scene version/reset
generation, `details_json`, `stage_timings_json`, and optional trace paths.
Developer harness and validation tooling (evidence under gitignored
`artifacts/manipulation_skills/`):

```bash
source scripts/env.sh
python3 scripts/export_skill_catalog.py --check
python3 scripts/demo_skills.py --mode controlled --demo pick_place_container
python3 scripts/validation/skills_validation.py write-manifest
python3 scripts/validation/skills_validation.py run
python3 scripts/validation/skills_live_validation.py write-manifest
python3 scripts/validation/skills_live_validation.py run
python3 scripts/demo_skills.py --mode ros --demo pick_place_container --seed 1011 --recover-safety
```

`--mode controlled` runs the disclosed controlled physical fixture (fast,
non-autonomous test fixture with exact fixture geometry); `--mode ros` launches
the full stack with real local models and executes one scripted episode through
the public action. The validation runners preserve per-episode cases/attempts and
frozen config/source hashes, use development seeds only, and never touch
held-out seeds 9001–9100.

Local symbolic-planning launch and validation (evidence under gitignored
`artifacts/task_planning/`):

```bash
source scripts/env.sh
colcon build --symlink-install
# Start local Ollama with the selected model installed (docs/SETUP.md Section 3.5).
ros2 launch embodied_bringup planning.launch.py \
    config_dir:="$PWD/config" model:=qwen2.5:1.5b-instruct keep_alive:=5m num_thread:=6

python3 scripts/validation/planning_validation.py verify-manifest
python3 scripts/validation/planning_validation.py run --split calibration \
    --model qwen2.5:1.5b-instruct \
    --expected-digest 65ec06548149b04c096a120e4a6da9d4017ea809c91734ea5631e89f96ddc57b \
    --keep-alive 10m --unload
python3 scripts/validation/planning_validation.py run --split final \
    --model qwen2.5:1.5b-instruct \
    --expected-digest 65ec06548149b04c096a120e4a6da9d4017ea809c91734ea5631e89f96ddc57b \
    --keep-alive 10m --unload
python3 scripts/validation/planning_validation.py summarize \
    --model qwen2.5:1.5b-instruct --split final
python3 scripts/validation/planning_ros_validation.py
python3 scripts/generate_planning_demos.py
```

`planning_validation.py` freezes instruction-scene pairs, independent expected
outcomes/goals/constraints and configuration/scene hashes; completed cases are
skipped on resume unless `--rerun` is supplied (superseded results are archived
under `attempts/`). `planning_ros_validation.py` requires a running local Ollama
server and selected model, launches `task_planner_node` in an isolated ROS
domain, and writes real-model ROS evidence; `scripts/generate_planning_demos.py`
renders a comparison figure from saved summary JSON only. The planner emits
symbolic JSON and never executes motion or skills.

### Reactive executive execution and bounded live qualification

```bash
source scripts/env.sh
colcon build --symlink-install
# Launch the full stack sequentially on CPU (Section 3.12 in docs/SETUP.md):
# simulation, perception, scene, motion, skills, local Ollama with
# qwen2.5:1.5b-instruct, planner, and:
ros2 launch embodied_bringup executive.launch.py \
    config_dir:="$PWD/config" trace_enabled:=true

# Issue a natural-language instruction through the executive action:
ros2 action send_goal /executive/execute_instruction \
    embodied_interfaces/action/ExecuteInstruction \
    "{instruction: 'Pick up the red cube and place it inside the blue container.', allow_clarification_request: true, resource_profile: cpu_only}" \
    --feedback

# Read-only behavior-tree snapshot/context and status:
ros2 service call /bt/snapshot embodied_interfaces/srv/GetBehaviorTreeSnapshot \
    "{task_id: ''}"
ros2 topic echo /executive/status

# Bounded resumable live qualification (one isolated stack per case, evidence
# under gitignored artifacts/executive/qualification/; nominal uses real local
# models with eval_mode=false, fault scenarios use evaluation-only injection):
python3 scripts/validation/executive_qualification.py preflight
python3 scripts/validation/executive_qualification.py list-cases
python3 scripts/validation/executive_qualification.py nominal \
    --case nominal_pick_place_container
python3 scripts/validation/executive_qualification.py fault --case invalid_llm_plan
python3 scripts/validation/executive_qualification.py summarize
```

The executive never writes actuators, generates trajectories, accesses
privileged simulator state, imports evaluator code, disables safety or clears an
e-stop. Bounded live qualification is single-case/bounded rather than a
full-system benchmark cohort; results and any not-run scenarios are recorded
honestly in [docs/TESTING.md](docs/TESTING.md).

### Unified full-system bringup and instruction CLI

```bash
source scripts/env.sh
colcon build --symlink-install
# Start the complete system (sim, safety monitor, motion, perception, scene,
# skills, planner, executive, readiness probe) CPU-only with eval_mode=false:
ros2 launch embodied_bringup system.launch.py \
    scenario:=basic_pick_place seed:=1012 \
    headless:=true viewer:=false eval_mode:=false \
    camera_rate:=0.25 resource_profile:=cpu_only \
    planner_model:=qwen2.5:1.5b-instruct planner_timeout_s:=300.0 \
    planner_keep_alive:=0s enable_trace:=true rviz:=false

# In another shell (source scripts/env.sh), wait for readiness and submit an
# instruction; default/max timeout 1500 s, human output with trace id/path:
python3 scripts/instruction_cli.py \
    "Pick up the red cube and place it inside the blue container." \
    --instruction-id demo-1 --timeout 1500

# Machine-readable JSON output and saved result (status/trace/plan/verification):
python3 scripts/instruction_cli.py \
    "Pick up the red cube and place it inside the blue container." --json \
    --save-result artifacts/system_integration/cli_result.json

# Clean shutdown: Ctrl-C in the launch terminal; verify no nodes remain:
#   ros2 node list (or ps for sim_node/executive_node) should be empty.
```

`eval_mode` defaults to `false`; evaluation-only `/sim_eval/*` services and
fault-injection proxies are never started by `system.launch.py`. Readiness
gates prevent the CLI from submitting before required interfaces are available
and safety is nominal; after a host-pause monitor latch, stop and use the
existing explicit `/safety/reset` workflow after verifying the robot is
stationary (the executive/CLI never auto-clear e-stops). The CLI exit codes are
0 success, 2 clarification, 3 infeasible, 4 perception-needed, 5 failed,
6 timeout, 7 cancelled, 8 e-stopped, 9 scene changed, 10 readiness/error and 64
usage error.

### Benchmark manifests, resumable runner and independent system evaluation

```bash
source scripts/env.sh
# Rebuild/verify frozen versioned manifests (live software/config hash checks):
python3 scripts/validation/benchmark_manifests.py build
python3 scripts/validation/benchmark_manifests.py write --replace   # explicit refreeze archives prior manifest
python3 scripts/validation/benchmark_manifests.py verify

# Inspect pending episodes (development mode rejects held-out seeds; use
# --execution-mode held_out_evaluation only for explicit held-out evaluation):
python3 scripts/validation/system_benchmark_runner.py list \
    --manifest benchmarks/manifests/full_system_instruction_smoke_v2.json \
    --pending --json
# Bounded dry-run (batch must be 1-3, default 1):
python3 scripts/validation/system_benchmark_runner.py run \
    --manifest benchmarks/manifests/full_system_instruction_smoke_v2.json \
    --family single_object_pick_place --max-episodes 1 --dry-run
# Bounded live run under the signal-safe supervisor (outer SIGTERM/SIGINT cancels
# the active CLI gracefully, escalates in bounded order, preserves partial metadata
# and classifies interruption as infrastructure_interruption):
python3 scripts/benchmark_runner_supervised.py \
    --supervisor-interrupt-reason "bounded maintenance timeout" -- run \
    --manifest benchmarks/manifests/full_system_instruction_smoke_v2.json \
    --max-episodes 1 --preflight-canary-s 10
# Bounded live qualification (preflight + unified launch + instruction CLI;
# evidence preserved under artifacts/system_integration/qualification/):
python3 scripts/validation/system_qualification.py preflight --canary-s 20
python3 scripts/validation/system_qualification.py run-qualification \
    --ros-domain-id 96 --startup-timeout-s 180
python3 scripts/validation/system_benchmark_runner.py summary \
    --manifest benchmarks/manifests/system_integration_qualification_v1.json
python3 scripts/validation/system_qualification.py startup-audit --ros-domain-id 93
```

Benchmark and qualification launches consume the committed
`config/benchmark_runtime.yaml` profile explicitly (camera rate/resolution,
planner/perception/scene timeouts, keep-alive, executive tick period,
auxiliary nice and single-thread BLAS/OpenMP/OpenCV caps plus
`LP_NUM_THREADS=2` and `TOKENIZERS_PARALLELISM=false`), propagate the
environment to the unified launch/fault proxies/CLI, warm the local Ollama
model with explicit CPU-only options, re-apply Ollama affinity/nice to both
the server and spawned `llama-server` runner after load, pin the harness/CLI
off the reserved safety CPU once the launch parent has inherited the full CPU
mask, and record actual process affinity/nice/threads, per-CPU utilization
and `/clock`, `/joint_states`, `/tf` arrival gaps. Static protocol validation
(`scripts/validation/benchmark_protocol_validation.py`) checks corrected Smoke
v2 scenario/selector/protected-object/instruction/criteria consistency,
pre-satisfied goals, expected-outcome and fault-probe rules, evaluation-mode
metadata and documented profile overlaps before execution.

The original full-system Smoke 12 profile was executed and aggregated in
bounded batches (see [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for all 18
attempts, per-episode outcomes, aggregate metrics and host-stall caveats). Its
executed and refrozen v1 manifests are preserved in
`benchmarks/manifests/archive/`; corrected Smoke v2
(`full_system_instruction_smoke_v2`) supersedes v1 with explicit per-seed
protocol corrections and an exact field-level diff artifact. The corrected
Smoke v2 manifest set was refrozen once for the runtime diagnostic fixes
(software `f91742d5…`, config `148b8e4b…`, Smoke v2 `39998020…`) and then
refrozen once after final process-isolated rendering changes with semantic
episode/seed/instruction/evaluation diff count zero (software `8f3a3042…`,
config `5c0ea901…`, current Smoke v2 hash `e4c7ebd6…`; preserved executed hash
`0929837f…`, pre-final `5cd763e5…`, v1 `b4395f69…`, prior manifest `39998020…`
and all run evidence remain archived/untouched). No episodes were executed
under the final manifest because the host-conditioned stabilization gate failed
before isolation and the post-isolation host-resource preflight was BLOCKED
(host free physical RAM 1186.5–1309.8 MiB, physical load 91–92%, commit
headroom 4273 MiB, no WSL2 thermal telemetry; guest MemAvailable 7644.5 MiB,
preflight canary 43.7 ms; zero benchmark attempts consumed). All other
benchmark profile/cohort executions, deferred populations, ablations and
held-out evaluation remain **NOT RUN**; frozen manifests define them without
fabricating results. See [docs/TESTING.md](docs/TESTING.md) and
[docs/BENCHMARKS.md](docs/BENCHMARKS.md) Sections 19.4–19.5 for verification
results, diagnostic evidence and host requirements.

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

# Scene-understanding validation and demonstrations
python3 scripts/validation/scene_validation.py manifest
python3 scripts/validation/scene_validation.py freeze
python3 scripts/validation/scene_validation.py evaluate-offline --split calibration
python3 scripts/validation/scene_validation.py evaluate-offline --split final --max-scenes 4 --save-cloud-seeds 1014
python3 scripts/validation/scene_validation.py summarize --split final
python3 scripts/validation/scene_tracking_validation.py
python3 scripts/validation/scene_motion_study.py
python3 scripts/validation/scene_live_validation.py --max-cases 4
python3 scripts/validation/scene_live_validation.py --tracking-sequence
python3 scripts/generate_scene_demos.py

# Local symbolic-planning validation and demonstration
python3 scripts/validation/planning_validation.py verify-manifest
python3 scripts/validation/planning_validation.py run --split calibration --model qwen2.5:1.5b-instruct --expected-digest 65ec06548149b04c096a120e4a6da9d4017ea809c91734ea5631e89f96ddc57b --keep-alive 10m --unload
python3 scripts/validation/planning_validation.py run --split final --model qwen2.5:1.5b-instruct --expected-digest 65ec06548149b04c096a120e4a6da9d4017ea809c91734ea5631e89f96ddc57b --keep-alive 10m --unload
python3 scripts/validation/planning_validation.py summarize --model qwen2.5:1.5b-instruct --split final
python3 scripts/validation/planning_ros_validation.py
python3 scripts/generate_planning_demos.py
```

Test markers include `unit`, `integration`, `sim`, `render`, `models`, `gpu`,
`slow`, `mock`, and `architecture`. Rendering tests require a headless EGL
runtime and are run locally (not in lightweight CI). Foundation-model and
local-LLM validation scripts require downloaded model weights or a local Ollama
service and remain outside the lightweight CI path; GPU tests remain opt-in.

Validation evidence is written under the gitignored `artifacts/` directory,
including `artifacts/simulation/measurements/`,
`artifacts/simulation/rendering_process/`,
`artifacts/simulation/demos/`,
`artifacts/simulation/grasp_validation/`,
`artifacts/benchmarks/diagnostics/` (host-gate/diagnostic evidence),
`artifacts/motion_planning/` (manifests, IK/planning/timing/execution/safety/
resource results, per-case execution records, and demonstration media/JSON),
and `artifacts/scene_understanding/` (frozen manifests, recorded-observation
and live ROS scene results, tracking/motion-study evidence, demos, and
preserved attempts), and `artifacts/task_planning/` (frozen calibration/final
planning manifests and scenes, per-case raw model attempts/traces/latencies,
model summaries/resources, and real-model ROS validation evidence).
Detailed test categories, commands, CI coverage, and measured results are in
[docs/TESTING.md](docs/TESTING.md).

### Test results

| Check | Result |
| --- | --- |
| `ruff check .` / `ruff format --check .` | PASS (`All checks passed!`; 295 files formatted) |
| Unit tests (`pytest -m unit tests`) | **521 passed** (75 deselected, 11 warnings, 45.75 s final clean run; includes documentation-link/media/history hygiene tests, process-renderer config/validation tests and existing suites) |
| Architecture boundary tests (`pytest -m architecture tests/architecture`) | **50 passed** (12.32 s; includes process-isolated renderer boundary/default/immutable-input checks plus existing privileged/ownership/isolation checks) |
| Headless simulation-core tests (`pytest -m "sim and not render" tests`) | **16 passed** (52.00 s) |
| RGB-D calibration/rendering tests (`pytest -m render tests`) | **12 passed** (48.59 s; local headless EGL; includes process-isolation equivalence/GIL/affinity/reload/crash tests and ROS crash-isolation/recovery) |
| ROS integration tests (`pytest -m "integration and not render and not models" tests`) | **45 passed** (222.23 s) |
| Unified startup audit (`system_qualification.py startup-audit`) | **PASS** on `eval_mode=false`: all 9 nodes present, `/system/ready` reached (20.4 s from preflight start including 5 s scheduler canary; 27.2 s total audit wall), safety/monitor `NOMINAL`, zero privileged services/topics and zero autonomous privileged clients, clean shutdown and no remaining autonomy processes |
| Bounded end-to-end live instruction qualification (`system_qualification.py run-qualification`) | **PASS — COMPLETE** on development seed 1012 (`basic_pick_place`, real local `qwen2.5:1.5b-instruct`, `eval_mode=false`, manifest hash `03a55da6…`, 461.5 s episode / 404.9 s CLI): autonomous `SUCCESS` with verified fresh `inside` goal; independent fresh public scene-graph evaluation passed (`privileged_ground_truth_used=false`, target footprint inside container interior, on-floor tolerance, `inside` relation `ASSERTED`); final safety `NOMINAL`, zero contact faults, trace + `/bt/snapshot`, clean runtime boundary and no remaining autonomy processes at teardown (perception_node required launcher SIGINT→SIGTERM escalation under load); zero operator resets. Previous attempts preserved (two startup host-pause readiness timeouts and one safe host-pause `ESTOPPED` stop); a noisy host window was blocked by preflight. Behavioral benchmark results are in the Smoke row below. |
| Full-system Smoke 12 benchmark execution (`full_system_instruction_smoke_v1`, executed manifest hash `b4395f69…` preserved in archive; refrozen hash `88209efb…` also archived) | **EXECUTED — host-stall-dominated:** 12/12 scheduled episodes attempted in bounded 1-episode batches; 18 preserved attempts (12 first + 6 one-time pre-instruction retries exhausted), 12/12 terminal records, 0 not_run. Outcomes: `success=1` (seed 1002 independent `left_of` already true initially; autonomous `PERCEPTION_NEEDED`/0 steps — discrepancy documented), `failed=7`, `error=3`, `safety_stopped=1`; 0 skill executions, 0 contact faults, 0 operator resets, 0 auto-cleared e-stops; 10 primary `HOST_SCHEDULING_STALL` episodes; host stalls 18/18 attempts, max gap 4.7431 s; peak RSS 5119.62 MiB, min available 3216.3 MiB, peak load1 13.995; thermal unavailable WSL2. Reporting defects fixed (fault-injection count, host-pause count, error ratio, instruction-submitted metadata) with regression tests; per-family/per-episode tables and protocol findings in [docs/BENCHMARKS.md](docs/BENCHMARKS.md). All larger suites/held-out remain **NOT RUN**. |
| Corrected Smoke v2 protocol/runtime execution (`full_system_instruction_smoke_v2`, preserved executed hash `0929837f…` archived; current refrozen hash `e4c7ebd6…` not executed; pre-final attempt preserved under archived hash `5cd763e5…`) | **BLOCKED/PARTIAL — host-stall-dominated:** static protocol validator passes corrected v2 (preserved v1 fails 87 findings); bounded run under preserved executed manifest `0929837f…` attempted seeds 1001–1003 (first attempts only, 0 retries) and stopped per bounded host-stall rule after three consecutive episodes with primary `HOST_SCHEDULING_STALL` or host-pause monitor latches. Seeds 1001/1002: readiness `joint_state_stale` latches from host scheduling gaps (scheduler max 2.0009 s / 0.8203 s; no instruction submitted). Seed 1003: readiness nominal, instruction submitted, initial observation attempt 1 failed `MISSING_OBSERVATION` after host stalls; monitor latched `ESTOP` on `clock_stall` + `joint_state_stale` 2.515 s; scheduler max 3.1063 s; supervisor sent graceful CLI cancellation, CLI `CANCELLED`/`CANCEL_GRACE_EXPIRED` at 617.087 s, clean launch shutdown rc 0, no invalid-context traceback; final safety `ESTOP`. Outcome categories: 3 `infrastructure_interruption`, 9 `not_run`, 0 task success/failure, 0 skills/contact faults/operator resets; first-attempt categories identical (retry attempts 0). Seed-1003 peak load1 9.837, peak RSS 4197.48 MiB, min available RAM 3283.47 MiB; pre-final archived attempt preserved (scheduler max 4.2737 s, peak load1 16.836). Exact pending first attempts: seeds 1004–1012 (9); seeds 1001/1002 error status eligible for at most one policy retry in a quiet window. Evidence under `artifacts/benchmarks/runs/0929837f…/`, `runs/5cd763e5…/`, `preflight_sessions/smoke_v2/`; details in [docs/BENCHMARKS.md](docs/BENCHMARKS.md) Section 19. All larger suites/held-out remain **NOT RUN**. |
| Real pretrained-model tests (`pytest -m models tests/test_perception_real_models.py`) | **2 passed** in 153.28 s (local pinned Grounding DINO Tiny + SAM 2.1 Hiera Tiny snapshots; real perception pipeline and ROS action; 1 expected model-type warning) |
| Bounded live runtime qualification (`skills_runtime_qualification.py`) | **PASS** — nominal seed-1009 privileged pick/place episode `SUCCESS` in 516.31 s (both skills `SUCCESS`, targeted post-observation `SUCCESS`, all independent physical checks true, final `NOMINAL`, zero contact faults, runtime boundary clean, 106 render frames/zero failures, one pre-manipulation startup host-pause explicit reset recovery 0.377 s); focused cancellation, deliberate e-stop/explicit-reset, and genuine stale-stream monitor-fault tests `all_passed=true` |
| Scene/perception/executive-focused tests | Included in unit/architecture/integration totals above (scene geometry/tracking/eligibility/collision, executive core/fault-injection/mock-ROS integration plus perception scene integration) |
| Full root pytest suite (`pytest tests`, collected once) | **NOT RUN as a single invocation**; selected suites above were run separately and overlap; no full-system benchmark results are implied |
| Host-conditioned runtime diagnostics and stabilization gate | **FAILED / BLOCKED:** objective fixes verified (post-read sampler timestamps; `llama-server` placement matching; `TOKENIZERS_PARALLELISM=false` removing 8-thread rayon pool 1→9 vs 1→1; harness/CLI affinity off safety CPU) with new unit tests. Development diagnostic runs found host free physical RAM 0.8–1.2 GB at idle dropping to 18 MB at startup (99% host physical load, CPU 100%), real-model warm-up stalls to 2.9584 s across all CPUs, and startup stream gaps `/clock` 3.0531 s, `/joint_states` 3.1151 s, `/tf` 3.1637 s with a 2.911 s `sim_node` control-step slow phase while independent per-CPU canaries were ≤0.3444 s; monitor latched `joint_state_stale` 1.170 s → `ESTOP`, CLI exit 5 before instruction submission, no perception/skills, clean shutdown rc 0, no leftovers. Offline probe showed in-thread renderer construction can hold the Python GIL 0.56–1.26 s; process-isolated rendering was implemented and verified offline/ROS (next row). All manifests refrozen once with zero semantic episode diff; executed hash `0929837f…` and all evidence preserved untouched. All larger suites/held-out **NOT RUN**. |
| Process-isolated headless rendering | **PASS (offline + sim/ROS tests); live host gate BLOCKED:** default spawned renderer child owns its model/mirror/EGL context, receives immutable value-copied snapshots, runs latest-only queue/generation/scenario filtering, reloads same process on reset, bounds startup/shutdown/crash with diagnostics and no auto-restart loop, and pins threads off reserved safety CPU with `LP_NUM_THREADS=2` + single-thread math/vision caps. Offline: child startup 0.601 s / parent wait 1.132 s, 320×240 frame 377.0 ms vs direct 378.1 ms, exact RGB/depth/pose/calibration/timestamp/depth-stat equality, parent heartbeat max gap 0.0 s vs control process 14.5 ms, child RSS 474.4 MiB, 6 child threads on CPUs 1–7. `sim_node`-only ROS probe: 809 `/clock`, 808 `/joint_states`, 808 `/tf`, max gaps 32.1/32.0/32.4 ms, 14 frames at 2.068 Hz, 0 failures, no slow phases/traceback. ROS crash test: simulator stayed alive, clock/joints advanced, safety services <0.5 s, no auto-restart, fresh renderer PID/frames after explicit reset. Post-isolation host preflight BLOCKED full-stack gate (host free physical RAM 1186.5–1309.8 MiB of 15676.8 MiB, physical load 91–92%, commit headroom 4273.4/52488.8 MiB, CPU mean 34.2%/max 49.3%, thermal unavailable; guest MemAvailable 7644.5 MiB, canary 43.7 ms); zero full-stack launches or benchmark attempts. Manifest set refrozen once after rendering changes with zero semantic diff: software `8f3a3042…`, config `5c0ea901…`, Smoke v2 `e4c7ebd6…`; previous `39998020…`/executed `0929837f…` preserved. |
| `colcon build --symlink-install` | PASS — 10 packages (75 s, including installed configuration/scenarios/launch resources) |
| `colcon test` / `colcon test-result --verbose` | PASS — 22 tests, 0 failures/errors/skipped (10 packages, 47.2 s) |
| Controller-compatibility grasp regression (cube seed 1021, cylinder seed 1041 via ROS actions) | **2/2 SUCCESS** (lift 0.1503 m / 0.1475 m; evidence under `artifacts/simulation/grasp_validation/controller_compat/`) |
| Perception final validation (40 frozen ROS scenes) | **40/40 SUCCESS**; core recalls 98.6% block family, 100% cube, 94.4% rectangular block, 88.6% cylinder, 97.5% container; precision 54.3%, recall 84.1%; matched mask IoU mean 0.970; color conditional accuracy 97.3% |
| Perception targeted validation (6 predefined requests) | **6/6 requests SUCCESS**; 84-query long batch split into 3 model batches; honest misses/ambiguity preserved |
| Perception safety/concurrency validation | **12/12 checks passed** (concurrent motion/cancel/e-stop/monitor/stale/timeout/reset/debug/callback responsiveness; details in `docs/TESTING.md`) |
| Scene calibration offline (3 compatible recorded observations) | **3/3 success**; 8/8 visible GT matched; XY median 4.00 mm (≤10 mm target), mean 3.21 mm, p95 5.08 mm |
| Scene final offline (40 development scenes, independent evaluator GT) | **40/40 scenes success**; 219/238 visible physical GT matched (92.0%); XY median 4.04 mm, mean 3.51 mm, p95 6.48 mm; support accuracy 100%; 0 contradictory relations; 19/19 unmatched GT covered by unknown obstacles; 10/10 obstacle GT collision-covered |
| Scene live ROS validation (20 fresh development scenes, real pinned models, `eval_mode=false`) | **20/20 success** perception→scene→motion; **zero unintended contacts**; `NOMINAL` safety 20/20; stale/post-update `SCENE_CHANGED` 20/20; runtime no privileged interfaces 20/20; scene update wall mean 94.24 s, planning mean 5.12 s, execution mean 0.788 s |
| Scene tracking validation | Synthetic 10/10 scenarios passed; genuine live 3-update sequence 3/3 success, ID stability 1.0, 0 duplicate tracks |
| Scene demonstrations | 5 genuine PNG figures 63–315 KB each (<2 MB), generated from saved graphs/recorded observations/live case |
| Local symbolic-planning frozen evaluation + real-model ROS validation | selected `qwen2.5:1.5b-instruct` **43/46 (93.5%)** outcomes correct, feasible plans 25/28, post-repair semantic valid 89.3%, wall mean 31.3 s, peak Ollama RSS 2537 MiB; comparison `qwen3:1.7b` 46/46 (100.0%) outcomes; real-model ROS validation passed 10/10 checks |
| Executive deterministic/mock-ROS/boundary suites | Included in final counts above: core behavior-tree, recovery/revalidation/goal verification/budget/cancellation/trace, fault metadata/corruption/triggers and mock-ROS executive pipeline/feedback/snapshot/status/cancel/recovery/ablation tests; all PASS |
| Executive bounded genuine live qualification (`executive_qualification.py`) | **PASS — 13/13 current cases** (2/2 nominal real-model `SUCCESS` + 11/11 evaluation-only fault scenarios PASS, 0 failed/not run; 43 attempt snapshots preserved). Nominal seed 1012 pick/place container `SUCCESS` 363.4 s with fresh `inside` verified; seed 1049 relative `left_of` placement `SUCCESS` 418.5 s (one preserved pre-completion host-pause `ESTOPPED` execution recovered by disclosed bounded operator reset, zero skill dispatch). Fault cases 106.1–236.4 s exercised real failures/recovery/terminal safety: corrupted plan rejection, temporary perception retry, stale scene rejection+inventory recovery, unreachable/occluded explicit stops, schema-valid obstacle rejection with refresh/alternative-grasp/replan, target/container displacement, slip width-loss + re-grasp, `robot_object_contact` safety stop with no auto e-stop clear, and user cancellation (ack 0.0432 s, result 5.7041 s, 0 late-result resume). Injection metadata recorded per case; min available RAM 3,139 MiB, peak load1 15.26, CPU thermal telemetry unavailable. Full randomized/family cohorts and full-system benchmarks remain NOT RUN |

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

### Motion-planning and control validation

These are component validation results on frozen development-seed cohorts
(not full-system benchmark results). Evidence is preserved under
`artifacts/motion_planning/`.

| Validation | Result |
| --- | --- |
| **IK service** (`artifacts/motion_planning/results/ik.json`) | **40/40** reachable targets solved within frozen tolerances (`0.001 m` position, `0.01 rad` orientation); max position residual `8.1e-5 m`, max orientation residual `3.7e-5 rad`; latency mean `0.0288 s`, max `0.0538 s`; all six invalid/unreachable/timeout/collision failure probes rejected with typed failure reasons |
| **Planning A (obstacle-free)** (`results/planning_a.json`) | **50/50** RRT-Connect plans valid and **50/50** TOPPRA timed; planning latency mean `0.138 s`, max `1.362 s`; timing latency mean `0.156 s`, max `0.491 s`; 0 limit violations; min sampled clearance ≥ `0.0159 m` |
| **Planning B (obstacle cases)** (`results/planning_b.json`) | **50/50** RRT-Connect plans valid (3.02 mean waypoints) and **50/50** TOPPRA timed; planning latency mean `0.317 s`, max `0.489 s`; timing latency mean `0.253 s`, max `0.619 s`; 0 limit violations; min sampled clearance ≥ `0.0154 m` |
| **Planning C (paired direct vs RRT)** (`results/planning_c.json`) | Direct-interpolation baseline on 50 obstacle-free cases **50/50** (not weakened/sabotaged); on the same 50 obstacle cases: direct **0/50** (all rejected `INVALID_PATH`), OMPL RRT-Connect **50/50** |
| **ROS execution A** (`results/execution_a.json`) | **50/50** executed through genuine `FollowJointTrajectory` actions with 0 failures, 0 unintended contacts/collision events, 0 safety escalations; max final error `0.0150 rad`, max tracking RMSE `0.0238 rad`, max sampled error `0.0684 rad` |
| **ROS execution B** (`results/execution_b.json`) | **50/50** executed with 0 failures, 0 unintended contacts/collision events, 0 safety escalations; max final error `0.0156 rad`, max tracking RMSE `0.0196 rad`, max sampled error `0.0677 rad` |
| **Carried-object planning/transport** (`results/carried.json`) | Robot-only direct path valid while carried direct path was rejected with collision on the obstacle; carried RRT-Connect succeeded (min sampled clearance `0.0104 m`, 3 waypoints); real physical grasp + transport completed `SUCCEEDED`, object displacement `0.227 m`, relative displacement change `0.0028 m`, zero unintended contacts, `NOMINAL` safety |
| **Trajectory timing summary** (`results/timing.json`) | **100/100** plans timed and independently validated with 0 limit violations; controller-reference max velocity ≤ `1.240 rad/s`, max acceleration ≤ `4.961 rad/s²` within Franka limits; conservative controller time scale mean `2.42` (including 2× tracking-lag buffer) |
| **Safety/cancellation experiment** (`results/safety.json`) | All required structured outcomes observed: `CANCELLED` (0.047 s end-to-end, 0.021 s reported client latency), `STALE_START`, `SCENE_CHANGED`, `ESTOPPED` (0.033 s end-to-end, 0.011 s service response), `RESET`, typed planning `TIMEOUT`, rejection while latched, explicit safety reset, independent monitor-injected limit violation → simulator `ESTOP` in `0.099 s` (1 request, 1 response, 3.4 ms response latency, 0 false-positive requests during nominal observation), stale joint-state stream → monitor-detected `ESTOP` in `0.697 s`, and cancellation during concurrent planning + active rendering in `0.066 s`. Note: the stale-stream escalation includes the 0.5 s simulation-time stale threshold, 0.15 s sustained-violation policy, evaluation tick, and e-stop round-trip; its 0.697 s end-to-end value is therefore above a strict 0.5 s end-to-end reading while the e-stop stop-response latency remains tens of milliseconds. |
| **Scenarios and resources** (`results/resources.json`) | 10 scene constructions mean `0.093 s` (median `0.049 s`), 30 scene updates mean `0.079 s` (median `0.050 s`); 30 repeated OMPL plans 30/30 with RSS delta `0.016 MiB`; process peak RSS `537 MiB`; CPU thermal telemetry unavailable (GPU temperature observable, unused) |

Frozen thresholds, manifests, and configuration hashes protect the final
cohorts; earlier exploratory/attempt results are preserved separately under
`artifacts/motion_planning/results/attempts/` and
`artifacts/motion_planning/execution/attempts/`. Controlled obstacle and
carried-object fixtures use explicit scenario geometry disclosed in evidence;
they do not derive geometry from privileged runtime ground truth.

### Open-vocabulary perception validation

Final evaluation ran through **genuine ROS 2 `/perception/detect` actions**
against `sim_node` with `eval_mode=true` and evaluator-only instance masks
rendered from the exact camera-frame snapshot (`stamp` + `reset_generation`);
all 40 frozen development scenes completed `SUCCESS` with frame-correspondence
checks passing. Configuration and manifests were frozen before the final
cohort (`config_hash b2f4d214c3e7d24baf3611d6624eda54e50ee951ba3feaaee9578aff75061e8c`,
`frozen_hash e4a8bfbb6c7b8f37f0b5d36ef6ae9a41b62701a2d712c41e094d884bfd9ae04d`).
Evidence is under `artifacts/perception/final/ros/`.

| Final perception metric (40 scenes, 264 visible GT instances) | Result |
| --- | --- |
| Completion / failures | **40/40 SUCCESS**, 0 failed final scenes; 12 earlier infrastructure/race attempts preserved under `attempts/` (never discarded) |
| Core recall@IoU 0.5 — block family | **98.6%** (71/72) |
| Core recall — cube | **100%** (54/54) |
| Core recall — rectangular block | **94.4%** (17/18) |
| Core recall — cylinder | **88.6%** (39/44) |
| Core recall — container | **97.5%** (39/40) |
| Overall detection (one-to-one matching, IoU ≥ 0.5) | 222 TP, 187 FP, 42 FN; precision **54.3%**, recall **84.1%**, F1 **0.660** (409 predictions) |
| Matched mask IoU | mean **0.970**, median 0.984, p95 0.994, max 0.995 (222 pairs); 0 empty-mask failures / 0 segmentation failures |
| End-to-end mask coverage (IoU ≥ 0.5) | **83.3%** (220/264 visible GT); mean end-to-end mask IoU 0.816 |
| Color conditional accuracy (matched detections) | **97.3%** (216/222); 3 unknown/ambiguous labels (1.35%) |
| Object + color end-to-end rate | **81.8%** (216/264) |
| Duplicate suppression | raw duplicate rate 12.4% (32/258 matched-eligible raw candidates) → **0 final duplicates**; 0 false suppressions; nested container/object retention **9/11 (81.8%)** |
| Visibility recall | VISIBLE **88.3%** (204/231); PARTIALLY_OCCLUDED **54.5%** (18/33); no fully occluded/out-of-view eligible GT in final scenes |
| Source breakdown | Grounding DINO 201 TP (color accuracy 99.0%, mean mask IoU 0.982); classical marked-region backend 21 TP (color accuracy 81.0%, mean mask IoU 0.855) |
| Per-category recall (selected) | tray 100% (16/16), cup 100% (8/8), apple 93.8% (15/16), marked_region 80.8% (21/26), elongated_fruit 75.0% (6/8), orange 43.8% (7/16), irregular_composite 0% (0/8), obstacle 0% (0/10) |
| Action wall latency | mean **55.70 s**, median **50.06 s**, p95 **86.24 s**, max **119.71 s** (min 29.53 s); first request after worker start includes model loading |
| Stage timing (mean) | detector 42.68 s (median 38.71 s, max 72.40 s); segmenter 7.04 s (median 6.39 s, max 11.82 s); color 0.10 s; region detection 0.18 s |
| Worker resources | ~2.0 GiB worker RSS with both models resident; safety validation process-tree peak ~3.3 GiB including simulator/monitor/motion and worker restarts; CPU-only, GPU unused |
| Observation capture note | 30/40 final scenes captured on the first attempt; 10 scenes used 1–3 evaluator capture retries (15 total) before inference because the best-effort camera bundle can complete in the evaluator client before the node commits its synchronized bundle; no inference was started for rejected captures |

Targeted validation (predefined, frozen configuration, real models; evidence
under `artifacts/perception/targeted/`) exercised six requests on final seeds
1011–1015 and 1050: novel/absent/unsupported phrases (`red cube`,
`blue cylinder`, `yellow cylinder`, `purple elephant`), targeted and ambiguous
queries (`red cube`, `blue container`, `small cylinder`, `small cube`), novel
descriptive phrases (`orange fruit`, `small green rectangular block`,
`white cup`, `purple irregular object`), ambiguous multi-cube query
(`small cube`), and an 84-query long batch split into **3** Grounding DINO text
batches. All six requests completed `SUCCESS`; results include correct
detections, honest misses (e.g., blue cylinder missed on seed 1011, purple
irregular object absent), false positives/incorrect matches, and ambiguity
outcomes preserved rather than hidden. The 84-query long batch processed all
84 queries in 3 batches with 2 final detections (54.3 s).

Concurrent safety validation (real pinned-model inference, simulator,
independent monitor, motion services; evidence under
`artifacts/perception/safety/`) verified all 12 checks: motion execution
(`3.01 s`, 48 feedback samples) and cancellation (`0.033 s` result latency)
during inference; e-stop during inference (service response `0.023 s`, action
abort result `0.024 s`, safety/monitor `ESTOP`, physical hold velocity
`0.055 rad/s` below the `0.1 rad/s` threshold); independent synthetic-monitor
injection to simulator `ESTOP` in `0.104 s` (1 request/response, 0 false
positives before injection); stale/missing observation rejection in `0.047 s`;
perception cancellation with ROS cancel acknowledgement `0.041 s`, worker
cancellation acknowledgement `0.143 s`, bounded worker termination `1.58 s`
and no late result; timeout discarding late results with worker termination
(`3.02 s`); reset invalidation returning `RESET_INVALIDATED`; continued camera
publication (72 frames during the long CPU inference); responsive clock/joint
callbacks (max gaps `0.083 s`); and on-demand debug image matching the source
observation. The final safety rerun occurred while external host load was
elevated (first inference wall `227.9 s`), so bounded timeouts and preserved
evidence were used; all checks still passed. The synthetic monitor stream is a
controlled test fixture; simulation safety is not hardware certification.

An equivalence check on an identical saved RGB observation (calibration seed
1001) compared the ROS action result with the ROS-free pipeline: 7/7 detections
matched with max confidence difference `1.9e-8`, minimum mask IoU `1.0`, and
7/7 color/source agreement.

### RGB-D scene-understanding validation

Independent evaluator-side scene metrics were computed from privileged
simulator snapshots only inside `embodied_eval`; autonomous scene code never
consumed ground truth. Offline recorded observations were provenance-verified
against settled simulator snapshots, explicitly labeled
`offline_artifact_replay`, and rejected as authoritative live planning input.
Live validation launched the real stack with `eval_mode=false`, real pinned
models, and the independent safety monitor, then executed fresh perception →
scene graph → planning-scene update → OMPL RRT-Connect → `FollowJointTrajectory`
on 20 development scenes.

| Scene-understanding validation | Result |
| --- | --- |
| Calibration offline (3 compatible genuine observations: ROS seed 1001, ROS-free seeds 1007/1008; frozen config) | **3/3 scenes success**, 8/8 visible GT matched; XY error mean 3.21 mm, median **4.00 mm** (≤10 mm target), p95 5.08 mm, max 5.12 mm; height error median 0.017 mm; long/short dimension error median 4.03/6.19 mm; footprint IoU mean 0.805; support accuracy 100%; spatial conditional accuracy 95.6% (43/45), 0 contradictions |
| Final 40-scene offline (provenance-verified recorded RGB-D, independent evaluator GT; frozen `scene_config_hash 7780cf29ceab…`, `perception_config_hash b2f4d214c3e7…`, `frozen_hash 4518d6aabd2c…`) | **40/40 scenes success**; visible physical GT 238, matched **219** (92.0%); visible recall 94.8% (201/212), partially occluded 69.2% (18/26); XY error mean 3.51 mm, median **4.04 mm**, p95 6.48 mm, max 31.82 mm; absolute height error median 0.030 mm, max 1.97 mm; long/short dimension error median 4.69/6.00 mm; footprint IoU mean 0.796; support-surface accuracy **100%** (219/219); mean geometry rejection rate 11.6% (reasons: 24 flat geometry, 11 invalid footprint, 11 invalid height, 5 visual-region-not-flat, 1 robot-surface) |
| Final Yaw & visibility | 87 yaw-observable matches: median error 1.25e-6 rad, p95 0.204 rad, max 1.571 rad (three near-square rectangular-block 90° axis/symmetry outliers); category coverage: container 40/40, tray 16/16, cup 8/8, obstacle 10/10, cylinder 43/44, rectangular block 17/18, apple 15/16, orange 12/16, cube 49/54, elongated fruit 7/8, irregular composite 2/8 |
| Unknown obstacles (depth-derived, unlabeled, robot-excluded) | 20 unknown nodes, **0 false unknown nodes**; 19/19 unmatched visible GT physical instances covered (100%; XY median 2.99 mm, mean 4.07 mm); 10/10 obstacle-category GT semantically matched and collision-covered (100%) |
| Spatial relations (D9 robot-base, independent GT) | Conditional accuracy **97.23%** (3726/3832), precision 96.53% (3726/3860), **0 contradictory predicted relations**; left_of/right_of accuracy incl. uncertain 100.0% (conditional recall 100%), in_front_of/behind 99.65%, near 93.08%, larger/smaller 93.40%, obstructing 91.67% (precision 100%); inside/on_top_of/supported_by had zero eligible matched-pair samples in this final cohort and are unit-tested separately |
| Live ROS perception→scene→motion (20 fresh development scenes, real pinned models, `eval_mode=false`, 8 scenarios) | **20/20 SUCCESS**; all `STABLE_AGED` + planning-usable with explicit warnings; scene update wall mean **94.24 s** (median 84.73, p95 161.02, max 195.30); downstream pipeline mean 5.32 s (median 3.72, max 11.59); planning mean 5.12 s (median 3.99, max 10.41, first goal delta succeeded 20/20); execution mean 0.788 s (max 0.841); min sampled clearance 23.1 mm; **0 unintended contacts**; safety `NOMINAL` 20/20; result code 0 20/20; stale-version and post-update plan rejection 20/20; runtime no privileged interfaces 20/20 |
| Tracking | Synthetic 10/10 scenarios passed (ID stability 1.0 stationary/moving, 0 duplicates, 0 ID switches, occlusion/reappearance, reset new ID, lifecycle, out-of-order rejection, damped surface shift); genuine live 3-update sequence: 3/3 success, 3/3 persistent IDs (stability 1.0), 0 duplicate tracks, ≤0.026 mm drift, in-flight e-stop check 13.4 ms with safety reset during active update |
| Offline motion study (`artifacts/scene_understanding/motion_study/`) | Seed 1011 semantic/decomposed-container scene: direct `INVALID_PATH` (12.29 mm, `right_finger-scene_obj_0002`) vs RRT-Connect success (3 waypoints, 21.73 mm, 1.484 s); seed 1018 unknown-obstacle-only payload: direct `INVALID_PATH` (14.90 mm, `left_finger-scene_obj_0009`) vs RRT-Connect success (3 waypoints, 21.70 mm, 0.950 s); stale/replay/version checks rejected; offline replay rejected by motion service |
| Scene pipeline performance (offline 40 scenes) | Downstream total mean 0.887 s (median 0.744, p95 1.553, max 4.872); table plane mean 0.118 s; instance extraction/geometry mean 0.371 s; obstacle discovery mean 0.095 s; relations mean 0.025 s; semantic consistency mean 0.041 s; tracking mean 0.0014 s; collision conversion mean 0.0007 s; process RSS mean 755 MiB (max 782 MiB); evaluation wall mean 13.84 s including provenance settling/rendering; CPU thermal telemetry unavailable |
| Live resources/thermal & preserved attempts | Process-tree peak RSS **4103.95 MiB** (real perception worker/models + simulator + scene + monitor + motion); available memory minimum 4723.85 MiB; host 1-min load up to 14.60; GPU temp 54.0–65.5 °C while GPU memory used 0 MiB; 27 live attempt files (6 earlier failed attempts preserved); independent monitor wall-stale e-stops occurred in 9/20 cases (11 explicit reset recoveries across reset/pre-motion), every event recorded; all 20 final motion executions ran with `NOMINAL` safety and zero unintended contacts |
| Scene tests/build | Scene/perception/eligibility/tracking/collision suites included in latest local totals; runtime reliability change-set suites: unit 330, architecture 34, sim non-render 16, integration non-render (non-model) 31 clean, render 8 clean, colcon test 22 passed; Ruff clean 222 files; 10-package colcon build |
| Genuine scene media (`docs/media/`) | 5 PNG figures **63–315 KB** each (<2 MB), generated from genuine saved graphs/recorded observations/live case; evidence JSON under `artifacts/scene_understanding/demos/` |

### Manipulation-skill validation

These are component validations on development seeds with frozen manifests
(held-out seeds 9001–9100 untouched), not full-system benchmark results.
Evidence: `artifacts/manipulation_skills/`.

**Current validation scope:** the controlled physical fixture below is a
disclosed non-autonomous fixture (exact fixture geometry, in-process MuJoCo) and
is not live perception-driven validation. The live ROS evidence below is a
five-case pilot only. Mandatory full-family live validation (>=30 container
pick/place episodes covering cubes and cylinders, >=10 relative placement,
>=10 two-block stacks, >=10 three-block stacks, >=10 marked-region pushes, and
genuine physical slip detection) has not yet been completed; no live
family-level success rates are claimed. Runtime reliability under CPU-only
host contention is qualified separately from the sustained cohort run: the
independent safety monitor treats monitor scheduling gaps as diagnostics only
(never discounting timers or converting stale data into fresh data), enforces
monotonic joint/safety/diagnostics timestamp and reset-counter ordering, guards
`/safety/trigger_estop` against stale reset-counter baselines, and requires
fresh `NOMINAL` safety status for motion execution. On hosts with >=8 logical
CPUs simulator physics/state threads share one dedicated safety CPU with the
independent monitor while rendering/llvmpipe threads use the remaining CPUs.
High-rate state subscriptions run on dedicated lightweight single-threaded I/O
executors; measured idle stack CPU dropped from ~430% to ~175% of one CPU in
local CPU-only runs. The frozen full-family live manifest (80 development-seed
episodes: 30 container pick/place covering cubes and cylinders selected for
existing release-clearance compatibility, 10 relative `left_of`, 10 two-block
stacks, 10 three-block stacks, 10 marked-region pushes, and 10 genuine
low-effort slip experiments) and its resumable fresh-stack runner with
independent evaluator-only ground-truth physical checks are implemented and
software-fingerprinted; the full cohort has not been executed. A bounded
runtime-qualification suite (preflight resources/thermal status, separate-
process stream/TF/camera monitor, focused cancellation, deliberate e-stop/
explicit-reset, and genuine stale-state monitor fault checks, and a bounded
live pick/place episode with independent physical evaluation) is used to
validate runtime behavior without weakening thresholds.

**Bounded live runtime qualification (CPU-only, real pinned local models,
one fresh privileged stack, development seed 1009, evaluator-only ground truth
with `eval_mode=true`):** the nominal live pick/place episode completed in
516.31 s with `pick` `SUCCESS` (38.17 s) and `place` `SUCCESS` (128.36 s). The
initial scene update succeeded in 210.11 s (`STABLE_AGED`, 197.31 s model
inference) and the targeted post-manipulation observation succeeded in
106.63 s (53.76 s inference), resolving a red cube-like target, blue container,
and the post-placement cube inside the container. Independent physical
evaluation passed every check: observed lift 0.1622 m, horizontal transport
0.1958 m, final target bottom 0.26799 m on the 0.26800 m container floor,
container XY offset (2.84 mm, 0.48 mm), neighbor cylinder displacement
3.2e-6 m, settled drift ~5e-13 m, consistent reset generation, and nominal
final safety (zero contact faults). One startup-period host-pause monitor
stale latch occurred before manipulation and was recovered only by explicit
`safety/reset` in 0.377 s (logged recovery); the runtime ROS graph showed no
privileged topics or autonomous privileged clients before/after, with only
the explicitly requested evaluation-only service present in `eval_mode=true`.
Focused live qualification tests also passed: synchronization cancellation
ack/result latency 0.0215/0.0439 s with joint movement after stop 0.0037 rad;
deliberate e-stop during motion at 0.0127 s trigger latency, 0.0349 s abort
result, 8.6e-5 rad hold drift and 0.0131 s explicit-reset service recovery;
genuine stale-state fault injection (stopping the synthetic joint stream)
detected/latched by the independent monitor in 2.58 s with simulator stale
estop message and explicit-reset recovery in 0.0202 s. Measured during the
nominal episode: joint/clock/TF p95 gaps 18.0/18.2/20.5 ms and max gaps
6.17/6.16/6.18 s from residual host scheduling pauses, joint simulation-stamp
age p95 10 ms, 27 monitor scheduling-gap warnings (max 2.93 s, diagnostics
only and never discounted into freshness or timer validity), all required
robot/camera TF frames present, process-tree peak RSS 5335.64 MiB (minimum
available memory 3415.09 MiB), mean 2.97 CPU cores (max 5.54), max 138 threads,
peak 1-minute load 9.74; per-process peak CPU (cores) included motion service
3.17, simulator 2.35, inference worker 2.25, skill server 1.55, scene 1.17,
perception node 0.97 and safety monitor 0.90, with peak RSS 2.54 GiB inference
worker, 1.01 GiB skill server and 0.56 GiB simulator. The rendering worker
published 106 frames at 0.227 Hz (target 0.25 Hz) with zero failures/dropped
frames. CPU thermal telemetry is unavailable in WSL2. Evidence is preserved
under `artifacts/manipulation_skills/reliability_audit/qualification/`
including earlier failed attempts.

**Frozen full-family manifest (not executed):** the 80-episode development-seed
live-validation manifest (30 container pick/place with 16 cubes and 14
cylinders selected for existing release-clearance compatibility, 10 relative
`left_of`, 10 two-block stacks, 10 three-block stacks, 10 marked-region pushes,
10 genuine low-effort slip experiments; calibration/pilot cases excluded and
held-out seeds untouched) is frozen at manifest hash
`a306bdac0d08fdebb79133daf2a5497a68ae17c20101850bbd4076836e901c80`
with config/runtime/script hashes verified; previous candidate manifests are
archived with history. The resumable runner and evaluator-only physical
checks are implemented, but this full cohort has **not** been executed; no
full-family live success rates are claimed.

**Controlled physical fixture (disclosed non-autonomous fixture with exact
fixture geometry and real MuJoCo contact physics; frozen manifest
`dea242e51656fbde23a93a4ff9468b0e6225577d6407869d29c790b838449812`):**
80/80 episodes completed, **76/80 success (95.0%)**, all thresholds met.
Per-family: container pick/place 29/30 (96.7%), relative placement 10/10
(100%), two-block stack 10/10 (100%), three-block stack 10/10 (100%),
marked-region push 8/10 (80%), low-effort slip stress 9/10 (90%). Every episode
ended `NOMINAL` with zero safety faults; the 59 placement successes ended
`RELEASED`. Failed episodes are preserved with typed outcomes: blocked
short-cube `NO_GRASP_FEASIBLE` (pick/place and slip seed 1003),
`PUSH_UNSATISFIED` displacement/lateral tolerance (1043; physical region
containment still held), and push `MOTION_PLAN_FAILED` joint discontinuity
(1050). Evidence preserves 80 final attempt files plus earlier probe/pre-fix
runs (`controlled_pre_fix`, `controlled_run2_before_push_fix`,
`controlled_probe_pre_final`, `controlled_pre_relation_fix`,
`controlled_relation_fix_intermediate`); no safety
thresholds were relaxed. Harness demos for `pick_place_container` and
`motion_skills` passed under `artifacts/manipulation_skills/demos/`.

**Fresh perception-driven live ROS pilot (real pinned local models,
`eval_mode=false`, runtime privileged-interface audit; frozen manifest
`06fbeeca9bd77af8f9280641e45e106b6f8ce2ba4092ed2f6169b013cfc26358`, 11 config
hashes, 92 runtime/interface/launch source hashes, development seeds
1011/1033/1049/1050/1052):** **5/5 cases succeeded** under one frozen
manifest — red cube pick/place into blue container (seed 1011), blue cylinder
pick/place into marked region (seed 1033), red cube relative `left_of` green
cylinder (seed 1049), yellow cube two-block stack on red cube (seed 1050), and
yellow cube marked-region push (seed 1052). **9/9 executed skills returned
`SUCCESS`** (`pick`/`place`, `stack`, `push`), final safety states were
`NOMINAL`, zero contact faults were recorded, and the runtime ROS graph had no
`/sim_eval` service or topic before or after every case. Case wall durations
were 243.39–363.88 s (mean 285.44 s, median 276.85 s); process-tree peak RSS was
4592.69 MiB including both local models, simulator, scene, motion, safety,
skill server, and driver. Four explicit safety-reset recoveries occurred in
the successful cases (`joint_state_stale`/`clock_stall` or a latch across
scenario reset under CPU-only host scheduling; all resets succeeded in
0.41–0.45 s) and every recovery is logged. All attempts are preserved: 80
attempt JSON files total, including 12 under the final manifest (5 successes
plus 7 `ESTOPPED` failures under host contention preserved and retried with
fresh stacks), and 17 superseded case/manifest snapshot directories. Stack
verification used a freshly observed target plus explicitly carried-over
support geometry when the stacked cube occluded its supporter
(`support_fresh=false`, basis `carried_over_prior_observation`), asserting
`on_top_of`/`supported_by` from reconstructed support-plane elevation and
midpoint-sampled footprint overlap (vertical gap 5.31 mm, footprint overlap
1.0, center offset 1.67 mm). Safety thresholds were not altered or bypassed.

### Local LLM symbolic-planning component validation

Frozen development manifest `cabcfefe5a89f52b082d2a7e6ab842b81850516da5f17ba67d015afedca9fb39` (46 cases, 20 families: 28 feasible `PLAN`, 8 infeasible, 6 clarification, 4 perception-needed; 26 synthetic + 20 recorded-observation scene graphs):

| Model | Outcomes correct | Feasible plans | First-attempt semantic valid | Post-repair semantic valid | Wall mean / median / p95 / max (s) | Peak Ollama RSS (MiB) |
| --- | --- | --- | --- | --- | --- | --- |
| `qwen2.5:1.5b-instruct` | 43/46 (93.5%) | 25/28 (89.3%) | 28.6% | 89.3% | 31.3 / 29.5 / 86.7 / 141.8 | 2537 |
| `qwen3:1.7b` | 46/46 (100.0%) | 28/28 (100.0%) | 64.3% | 100.0% | 37.5 / 36.2 / 125.4 / 128.1 | 6138 |

Independent invalid-plan acceptance count: selected 0, comparison 0; security guard cases (0 non-catalog, 0 unsafe content for selected).

Failed cases preserved: selected F01_pick_place_container_seed_1011, F09_multi_red_designated_seed_1013, F10_multi_red_designated_seed_1018; comparison none.

Calibration (8-case separate split tuned before freezing: 6 feasible + 1 clarification + 1 infeasible): `qwen2.5:1.5b-instruct` 8/8 correct, feasible 6/6, wall mean 49.3 s, peak RSS 1444 MiB; `qwen3:1.7b` 8/8 correct, feasible 6/6, wall mean 60.1 s, peak RSS 2633 MiB. `qwen3:4b` calibration took 168.3 s (success) and 448.2 s (failed after 2 repairs), peak RSS ~3174 MiB, min available ~3730 MiB and was unsuitable; its partial evidence is preserved and it was not run on the frozen set.

Real-model ROS validation (`task_planner_node`, `qwen2.5:1.5b-instruct`, digest verified, isolated ROS domain 93): **PASS** — `busy_and_scene_change_late_response`=pass, `missing_model`=pass, `model_preflight`=pass, `real_model_cancellation`=pass, `real_model_timeout_late_response`=pass, `real_schema_constrained_plan`=pass, `runtime_interface_boundary_audit`=pass, `stale_scene_precheck`=pass, `unavailable_server`=pass, `unsafe_instruction_boundary`=pass; real plan wall 94.7 s, timeout wall 1.6 s, cancel ack/result 0.07/0.10 s. Checks cover schema-constrained real generation/feedback/result fields, busy rejection, real `SCENE_CHANGED` late-result rejection, pre-generation stale version/freshness `STALE_SCENE`, request timeout and real cancellation with late-response discarding and immediate node responsiveness, deterministic unsafe/ambiguity guards, `OLLAMA_UNAVAILABLE`, `MODEL_UNAVAILABLE`, and runtime graph absence of execution/privileged interfaces.

These are component validations on frozen development data/synthetic fixtures,
not full-system benchmark episodes; held-out benchmark seeds 9001–9100 remain
untouched and all benchmark profiles/ablations other than the executed Smoke 12
profile remain **NOT RUN**. Planning
outputs are symbolic and are not executed by `task_planner_node`. Model weights
are local and gitignored; raw model outputs, failed attempts, calibration
evidence for unsuitable candidates, and evidently invalid accepted-plan checks
are preserved under gitignored `artifacts/task_planning/`.

## Demonstrations

### Open-vocabulary perception

![Open-vocabulary inventory detection](docs/media/open_vocabulary_detection.png)
*Genuine Grounding DINO Tiny detections and SAM 2.1 Hiera Tiny masks from a
saved final-validation observation (seed 1011), rendered directly from the
model output with concise labels (class, deterministic mask color, confidence).*

![Instance segmentation masks](docs/media/instance_segmentation.png)
*Genuine SAM 2.1 Hiera Tiny instance masks from a saved final-validation
observation (seed 1013); masks are decoded from the exact RLE payload returned
by the perception action and overlaid without manual correction.*

![Deterministic mask color classification](docs/media/tabletop_color_classification.png)
*Deterministic mask-restricted color classification on genuine model masks and
RGB pixels (crops are masked, not hand-labeled), showing predicted color,
confidence, mask quality, and matched query for representative objects.*

![Targeted object queries](docs/media/targeted_object_queries.png)
*Genuine targeted-query outputs on saved validation observations: novel
referring phrases, absent/unsupported phrase behavior, and ambiguous queries;
all overlays are rendered from the saved real-model predictions.*

![Perception evaluation summary](docs/media/perception_evaluation.png)
*Final 40-scene perception evaluation metrics computed with independent
evaluator instance masks: core category recall, per-category precision/recall,
overall detection/mask/color metrics, and visibility groups.*

### RGB-D scene understanding

![Scene RGB and reconstructed instance point clouds](docs/media/scene_rgb_instance_pointclouds.png)
*Recorded RGB observation with genuine perception masks alongside reconstructed
world-frame instance point clouds for final development seed 1014.*

![Estimated 3D object boxes and positions](docs/media/scene_3d_bounding_boxes.png)
*Estimated 3D oriented geometry and positions from the reconstructed scene graph
for seed 1014, colored by node kind.*

![Robot-base spatial relations](docs/media/scene_spatial_relations.png)
*Deterministic D9 spatial relations computed in the robot-base frame for seed
1011.*

![Semantic objects and depth-derived unknown obstacles](docs/media/scene_unknown_obstacles.png)
*Semantic objects contrasted with conservative depth-derived unlabeled unknown
obstacles for seed 1018.*

![Live perception-derived collision scene and executed motion](docs/media/scene_perception_motion.png)
*Live perception-derived collision scene and executed collision-aware motion
with sampled clearance, zero unintended contacts, and safety result from a
genuine live ROS validation case.*

### Local symbolic planning

![Frozen local symbolic-planning evaluation](docs/media/planning_evaluation.png)
*Genuine frozen development-set comparison rendered from saved summary JSON:
overall outcome/plan/semantic-validity rates, per-family outcome-correct rates,
and expected-status categories for the two compact local CPU models, with
manifest/hash and latency/RSS annotations. These are component validation
measurements, not full-system benchmarks.*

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

### Collision-aware motion planning

![Collision-aware planned motion](docs/media/collision_aware_motion.gif)
*Genuine simulator frames captured while a ROS 2 `FollowJointTrajectory` action
executed the frozen RRT-Connect path for obstacle case B01 (38 frames, `NOMINAL`
safety, zero contact faults, 69 feedback samples, tracking RMSE 0.0105 rad,
max error 0.0495 rad, final error 0.0073 rad).*

![Direct interpolation vs OMPL RRT-Connect](docs/media/motion_planner_comparison.png)
*TCP path comparison on the same frozen obstacle case B00: direct joint
interpolation is rejected (`INVALID_PATH`), while OMPL RRT-Connect finds a
3-waypoint collision-free detour (min sampled clearance 0.0179 m, planning time
0.361 s). The controlled obstacle fixture is explicitly disclosed.*

![Planned trajectory tracking](docs/media/trajectory_tracking.png)
*Desired vs actual joint feedback recorded during genuine ROS execution of the
same planned trajectory (69 feedback samples; tracking RMSE 0.0105 rad, max
error 0.0495 rad).*

![Carried-object transport](docs/media/carried_object_clearance.gif)
*Controlled physical grasp and carried-object transport around an obstacle
fixture. The object is held only by simulated gripper contact/friction; the
carried-object geometry is attached in the isolated planning model for clearance
checks, never in the live simulation. Transport completed `SUCCEEDED` with 49
camera frames, zero unintended contacts, relative displacement change 0.0030 m,
and `NOMINAL` safety. This is a controlled fixture, not autonomous
perception-guided manipulation.*

![Safety monitor interrupting planned motion](docs/media/safety_monitor_estop.gif)
*Genuine simulator frames while the independent `safety_monitor_node` observes a
synthetic joint-state stream, detects an injected joint-limit violation, calls
the real `/safety/trigger_estop` service, and interrupts an active planned
trajectory on `sim_node` (`ESTOPPED`, 17 frames, simulator `ESTOP` 0.076 s after
injection, 1 e-stop request/response). The injected fake stream is a controlled
test fixture and does not modify live simulation state; this is simulation
safety, not hardware certification.*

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

- **Autonomous pipeline, integration and benchmark scope:** perception, RGB-D
  scene understanding, local symbolic planning, the behavior-tree executive,
  motion planning, geometric manipulation skills, unified system launch,
  readiness probe, instruction CLI, versioned benchmark manifests, resumable
  bounded runner and independent system evaluator are implemented and verified
  by unit/architecture/integration tests, the eval_mode=false startup audit and
  one bounded end-to-end live qualification episode.
  The frozen full-system **Smoke 12** profile was executed in bounded
  one-episode batches: 12/12 scheduled episodes attempted, 18 preserved
  attempts (12 first attempts + six allowed one-time pre-instruction retries),
  12/12 terminal records; however, external WSL2 host scheduling stalls caused
  readiness/startup latches or safety stops in 10 primary categorized episodes,
  only 6/12 episodes reached instruction submission, zero skill steps executed,
  and the sole independent task success (seed 1002) came from a pre-existing
  `left_of` relation while autonomous execution returned `PERCEPTION_NEEDED`.
  The Smoke evidence is therefore **not** a manipulation reliability estimate.
  The consolidated 80-episode manipulation cohort, deferred nominal 20, deferred
  fault 33, Standard 50, Extended 100, live perception-driven execution across
  all families, ablations and held-out evaluations remain **NOT RUN**; bounded
  startup/runtime qualification evidence is not a full-system benchmark.
  Bounded end-to-end live instruction qualification passed once on development
  seed 1012 with `eval_mode=false` and independent public scene-graph
  evaluation; that single-case qualification is not a benchmark population.
  WSL2 host scheduling stalls remain an external risk that can conservatively
  trigger the independent monitor's e-stop (previous attempts and logs are
  preserved without weakening thresholds or auto-clearing e-stops). The
  executive coordinates existing validated skills and never replaces motion
  planning, generates trajectories, or accesses privileged state.
- **Perception accuracy and scope:** final 40-scene ROS validation achieved
  strong core-category recall (block family 98.6%, cube 100%, rectangular block
  94.4%, cylinder 88.6%, container 97.5%) and high matched-mask IoU (mean 0.970),
  but overall detection precision is 54.3% with 187 false positives across 409
  predictions; irregular_composite (0/8) and static obstacle (0/10) categories
  were not recalled, orange recall is 43.8%, partially occluded recall is 54.5%,
  and the classical marked-region backend has 80.8% recall and lower color
  accuracy (81.0%). Model outputs are box-prompted and can hallucinate or
  over-detect; scene understanding separately estimates 3D geometry from
  calibrated depth and masks with explicit uncertainty and conservative
  unknown-obstacle handling. Model inference is CPU-only and
  slow (action wall mean 55.7 s, max 119.7 s; ~2 GiB worker RSS); GPU profiles
  are unverified. The best-effort RGB-D topics can occasionally require an
  evaluator capture retry before the node commits a synchronized bundle
  (10/40 final scenes used 1–3 retries; 12 earlier runner attempts are preserved
  as failures under `artifacts/perception/final/ros/attempts/`). The SAM 2.1
  checkpoint emits a Transformers `sam2_video` model-type warning while
  producing valid single-image masks.
- **3D scene-understanding scope:** geometry is estimated from single-view
  calibrated RGB-D and perception masks. Fully occluded objects, hidden back
  faces, and free space behind visible surfaces cannot be observed; dimensions
  and positions carry explicit uncertainty, yaw is unobservable for
  rotationally symmetric shapes and only defined modulo symmetry for cubes and
  boxes, and visually identical exchanged objects cannot be reliably
  re-identified. Semantic misses can leave conservative unlabeled
  `unknown_obstacle` OBBs; containers are decomposed into bottom/walls (or
  conservative solid geometry when hollow interior is unsupported). CPU-only
  inference is slow (tens of seconds per scene update), so graphs captured
  outside the short fresh window are planning-usable only as explicitly labeled
  `STABLE_AGED` when generation/joints/camera remained stable and within age
  limits. On a CPU-saturated host, long inference can starve ROS streams enough
  that the independent safety monitor latches an e-stop; validation records
  every trip and explicit safety reset. Offline recorded-observation graphs are
  non-authoritative for live planning.
- **Motion-validation scope:** the IK, planning, execution, carried-object, and
  safety studies are component validations on frozen development-seed fixtures,
  not full-system benchmark runs. Discretized collision checking samples
  configurations rather than proving continuous collision freedom; OMPL is
  probabilistic with a bounded deadline and can return typed failure. Carried
  transport uses a controlled grasp/geometry fixture and explicit estimated
  geometry, not autonomous perception. Monitor-injected faults are synthetic
  ROS test messages, and simulation safety is not hardware safety certification.
  CPU thermal telemetry is unavailable on the WSL2 host; bounded batches and
  process cooldowns were used.
- **Manipulation-skill scope:** grasp/placement geometry is estimated from the
  single-view scene graph and is intentionally conservative; cluttered or
  short objects with blocked top-down approaches can return
  `NO_GRASP_FEASIBLE`, and pushing relies on simulated friction/contact physics
  (lateral drift and typed failures are reported honestly rather than relaxed
  away). CPU-only targeted verification during a held grasp takes tens of
  seconds; the live perception-driven pilot uses proprioceptive grasp
  verification plus fresh post-placement/push targeted perception, while the
  controlled fixture exercises visual pick verification and deliberate
  low-effort slip stress without inference latency. Conservative robot-exclusion
  volumes can hide objects near the arm during fresh observation, so push
  retreat clears the tool by 0.15 m before verification. When a stacked object
  occludes its supporter in the fresh targeted view, verification requires the
  stacked target itself to be freshly observed and explicitly reuses the prior
  freshness-validated support geometry (marked carried-over) to assert
  `on_top_of`/`supported_by` from support-plane elevation and sampled footprint
  overlap. CPU-only software rendering and host contention can transiently
  delay fresh camera frames or cause the independent safety monitor to latch a
  wall-stale joint-state/clock e-stop; the validation harness records every
  attempt/recovery and retries cases externally without weakening safety
  thresholds (the final frozen live pilot passed 5/5 after preserving 7
  host-contention `ESTOPPED` attempts under that manifest). Thresholds and
  observations remain simulation-specific and are not hardware validation.
- **Local symbolic-planning scope and performance:** deterministic instruction
  parsing/grounding supports the documented symbolic patterns and scene
  entities; unsupported or unsafe instructions are rejected rather than
  interpreted freely. Compact CPU models are schema-constrained and require a
  strict prompt/grounding path; generation latency is tens of seconds on CPU,
  and a larger calibrated model (`qwen3:4b`) was unsuitable due to latency/
  memory pressure. Cancellation aborts the client request socket and discards
  late responses, but Ollama may finish an aborted CPU generation internally.
  The frozen development evaluation covers 46 cases across 20 families and two
  compact models, including 18 deterministic-guard outcomes and 28
  model-planned cases; it is component validation, not a held-out full-system
  benchmark, and uses synthetic or recorded scene graphs rather than a live
  perception→planning ROS loop. Independent evaluation checks semantic outcome
  correctness/goals/constraints/safety; schema-constrained invalid plans are
  never accepted as executable. The planning node does not execute plans or
  sequence skills, and frozen full-family live manipulation validation remains
  outstanding.
- **Behavior-tree executive scope:** recovery policies are deterministic,
  configured, and bounded; they do not guarantee recovery from arbitrary
  failures or unreachable/unsafe scenes, and safe termination deliberately
  stops without motion when safety/freshness/budget/authorization gates fail.
  Closed-loop verification depends on fresh CPU-only perception observations
  (tens of seconds each) and therefore total instruction wall time is dominated
  by perception and local LLM latency; `closed_loop_verification=false` yields
  an explicitly unverified `SKIPPED_UNVERIFIED` outcome and is not physical
  success. `py_trees_ros` is not installed, so the ROS bridge is a thin custom
  asynchronous `rclpy` adapter. Fault-injection scenarios use evaluation-only
  proxy/simulator interfaces and physical simulator faults, not hardware faults;
  the bounded 13-case development-seed qualification covers two nominal flows
  and all 11 configured fault scenarios (13/13 current PASS), but it is not a
  randomized nominal/fault population, several fault cases end in bounded safe
  failure after partial recovery rather than task completion, host-pause
  monitor latches occurred under CPU contention and are disclosed/preserved
  (including one nominal operator explicit reset with zero skill dispatch),
  and the frozen full-family manipulation cohort and full-system benchmarks
  remain NOT RUN. Simulation safety is not hardware certification.
- **Privileged-fixture physics validation:** grasp validation uses
  privileged object poses and test-only IK for a controlled cube/cylinder
  fixture; it is not autonomous perception-guided manipulation. Only a single
  target object is present in the validation scenarios, with yaw randomization
  bounded to ±20°.
- **CPU rendering throughput:** offscreen Mesa `llvmpipe` rendering takes
  ~170 ms mean per 640×480 RGB-D frame; conservative default camera rate is
  1 Hz (2 Hz verified at 320×240). Synchronous high-rate camera streams are not
  validated. Headless rendering runs in a process-isolated child by default with
  bounded latest-only scheduling, immutable snapshots, renderer affinity off
  the reserved safety CPU and forced thread caps; offline/ROS tests verify
  bit-exact RGB-D output, no parent GIL stall, bounded crash/reload handling and
  safety responsiveness, while CPU usage and memory increase substantially
  while rendering (child RSS ~474 MiB at 320×240 in measurement). A crashed or
  timed-out renderer stops publishing frames until explicit scenario reset
  replaces it (no automatic restart loop); live host-gated full-stack execution
  remains blocked by external host physical RAM/CPU conditions (Section 19.5).
- **Interactive viewer unavailable under WSLg:** the GLFW viewer probe timed
  out historically; headless EGL rendering is fully operational and documented.
  RViz is optional and displays TF/camera images without robot meshes because
  no dedicated `franka_description` package is available.
- **Controller and planner scope:** the simulation arm controller uses
  deterministic cubic Hermite interpolation with optional velocity/acceleration
  waypoints, feedback PI correction, and limit checks; TOPPRA-timed paths and
  collision-aware OMPL planning are integrated and validated. The controller
  does not provide torque/force control or hardware-certified safety; simulated
  safety is not hardware safety certification. Motion planning consumes
  explicit collision objects and robot state, including live scene-graph
  collision payloads; it does not subscribe automatically to scene updates and
  no skill/executive layer selects motions yet.
- **Safety-monitor scope:** the independent monitor observes legitimate ROS
  interfaces (joint states, clock, safety status, diagnostics), uses
  sustained-violation timing, monotonic message/reset ordering and
  explicit-reset latching, and requests the simulator's authoritative e-stop
  service with an atomic reset-counter guard; schedule gaps are diagnostics
  only and never extend freshness or timers. Unavailable safety status blocks
  motion execution. Fault injection in validation is synthetic ROS input;
  contact thresholds remain simulation-specific.
- **Privileged boundary scope:** the evaluator boundary is an architectural
  data-access boundary (static AST checks plus runtime ROS graph/service and
  telemetry audits), not a complete security sandbox.
- **Benchmarks:** the full-system Smoke 12 profile has been executed and
  aggregated (host-stall-dominated; detailed tables and caveats in
  [docs/BENCHMARKS.md](docs/BENCHMARKS.md)); all other benchmark profiles,
  cohorts, deferred populations, ablations and held-out evaluation remain
  **NOT RUN**. Contact-physics validation and component measurements are not
  benchmark results. The earlier frozen 80-episode manifest (`a306bdac…`) is
  preserved untouched; the current consolidated successor manifest
  (`92014743…`, archived predecessors preserved) updates code/config bindings
  while preserving composition and requires later requalification. Held-out
  seeds 9001–9100 are rejected in development execution mode and remain reserved
  for explicit held-out evaluation; zero held-out seeds have been consumed.
  Versioned Smoke v2 corrects the v1 protocol/scenario defects (pre-satisfied
  goal, unsupported or missing selectors, stack-order mismatch and fault-probe
  invocation rule) and passes static protocol validation with zero findings;
  archived v1 manifests, preserved attempts and exact field-level diffs remain
  available. Corrected Smoke v2 live execution is blocked/partial as summarized
  above; all larger benchmark populations remain NOT RUN.
- **GPU execution not validated:** CUDA PyTorch wheels are specified but only the
  CPU-only profile has been validated. CPU thermal telemetry is unavailable on
  the audited host.
- **Library notes:** `py_trees_ros` requires an admin apt installation; OMPL
  2.0.3 emits nanobind leak diagnostics at shutdown with exit code 0; SAM 2.1
  emits a model-type warning through Transformers while producing valid masks.

## Planned capabilities

The feature-based technical roadmap is maintained in
[docs/ROADMAP.md](docs/ROADMAP.md). Deferred capabilities after v0.1.0:

- **Benchmark execution and held-out evaluation:** execute the frozen
  consolidated 80-episode manipulation cohort, deferred nominal 20 / fault 33
  populations, Standard 50 / Extended 100 full-system profiles and configured
  ablations on a host with adequate quiet physical RAM/CPU/thermal headroom, and
  run explicit held-out evaluation on reserved seeds 9001–9100. Smoke 12 has
  been executed (host-stall-dominated); corrected Smoke v2 live execution is
  blocked/partial; all larger suites remain **NOT RUN**.
- **Optional validation and platform work:** validate optional local GPU
  resource profiles on suitable hardware, and add dedicated ROS evaluation-node
  packaging or `py_trees_ros` integration only if operational requirements and
  environment verification justify them.

## Licensing and attribution

Project source code and documentation are licensed under **Apache-2.0** (see
[LICENSE](LICENSE)). Third-party dependencies and pretrained models retain
their own licenses; the complete audit with official source links, model-card
verification, dependency licenses and media provenance is in
[docs/ATTRIBUTION.md](docs/ATTRIBUTION.md) and
[docs/SETUP.md](docs/SETUP.md). Key attributions:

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
- **Qwen2.5 / Qwen3** models (Apache-2.0) served locally via **Ollama** (MIT).
  The selected planning model is `qwen2.5:1.5b-instruct`, compared with
  `qwen3:1.7b` and calibrated with `qwen3:4b`; model weights are never
  committed to this repository.
- Other major dependencies include MuJoCo (Apache-2.0), Mink (Apache-2.0), OMPL
  (BSD-3-Clause), TOPPRA (MIT), Open3D CPU (MIT), PCL-free direct NumPy
  geometry, PyTorch/TorchVision (BSD-3-Clause), Transformers (Apache-2.0),
  Pydantic (MIT), py_trees (BSD-3-Clause), OpenCV (Apache-2.0), and ROS 2 Jazzy
  (Apache-2.0). Optional unvalidated GPU PyTorch wheels and the evaluation-only
  Ruckig dependency are documented in [docs/ATTRIBUTION.md](docs/ATTRIBUTION.md).
