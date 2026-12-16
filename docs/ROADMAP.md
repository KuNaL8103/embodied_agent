# Development Roadmap — embodied_agent

The project consists of exactly 10 planned development tasks. Task 1 is complete
and verified; Tasks 2–10 are planned and not yet started in this repository.

## Mandatory README maintenance rule

Every future development task **must update `README.md` before committing and
pushing** (current status, completed features, stack, architecture, install/build/
launch/usage commands, repository structure, testing instructions, verified test
and benchmark results, limitations, roadmap checklist, and diagrams/demos when
available). Each task commit must include its README updates. Never advertise
unimplemented functionality.

## Permanent Git workflow

- All future development takes place directly on `main`.
- Every successfully verified task must be committed and pushed directly to
  `origin/main`; routine development does not require pull requests.
- `README.md` must be updated after every task (see maintenance rule above).
- Preserve the existing `dev` branch without deleting it.
- Never force-push or rewrite history.
- Task 10 creates the final stable release directly from `main`, without
  requiring a development-branch merge.

## Task status overview

| Task | Title | Status |
| --- | --- | --- |
| 1 | Repository initialization, environment audit, architecture and CI | **COMPLETE (verified)** |
| 2 | MuJoCo Franka Panda simulation and ROS 2 integration | Planned |
| 3 | Kinematics, collision-aware motion planning and control | Planned |
| 4 | Open-vocabulary visual perception | Planned |
| 5 | 3D scene understanding and spatial reasoning | Planned |
| 6 | Autonomous geometric manipulation skills | Planned |
| 7 | Local LLM task reasoning and symbolic planning | Planned |
| 8 | Behavior tree execution and autonomous recovery | Planned |
| 9 | Full-system integration and quantitative benchmarking | Planned |
| 10 | Final hardening, documentation and project release | Planned |

---

## Task 1 — Repository initialization, environment audit, architecture and CI

- **Status:** COMPLETE (verified locally and CI — see completion report/TESTING).
- **Objective:** Establish and validate the technical foundation: repository
  hygiene, environment audit, reproducible ROS 2 Jazzy + Python 3.12 virtual
  environment with venv-dependency proof, 10 package scaffolds, provisional v0
  interfaces, architecture decisions D1–D12, privileged boundary tests, benchmark
  architecture, mandatory dependency smoke tests, documentation, and CI.
- **Dependencies:** Existing empty GitHub repository; Ubuntu 24.04 LTS; ROS 2
  Jazzy; Python 3.12; network access for pinned assets/models; no GPU required.
- **Deliverables:**
  - `scripts/audit_env.sh`, `setup_env.sh`, `env.sh`, `fetch_assets.sh`,
    `download_models.sh`, `run_tests.sh`, `scripts/smoke/*`
  - `artifacts/env_audit.json` and `artifacts/task_1/` evidence (gitignored)
  - `config/*.yaml`, `config/profiles/{cpu_only,gpu_split,gpu_full}.yaml`
  - `src/embodied_*` (10 packages) with compiled v0 custom interfaces
  - `tests/` unit, architecture boundary, integration, and fixture tests
  - `benchmarks/splits.yaml`, profiles, instruction families
  - `docs/ARCHITECTURE.md`, `SETUP.md`, `INTERFACES.md`, `TESTING.md`,
    `BENCHMARKS.md`, `TROUBLESHOOTING.md`, `ROADMAP.md`
  - `README.md`, `AGENTS.md`, `CLAUDE.md`, `CHANGELOG.md`, `LICENSE`
  - `.github/workflows/ci.yml` verified green
- **Acceptance criteria:** A1–A28 satisfied (see completion report and
  `docs/TESTING.md`); all 9 smoke-test categories pass; CPU-only foundation
  validated; optional GPU/viewer/RViz checks do not block unless mandatory.
- **Known limitations delivered:** Functional robotics nodes are not implemented;
  `py_trees_ros` unavailable without admin; interactive WSLg viewer timed out;
  GPU acceleration not validated; OMPL 2.0.3 emits shutdown leak diagnostics.
- **README maintenance:** Completed; Task 1 status, smoke evidence, and docs are
  reflected in `README.md`.

## Task 2 — MuJoCo Franka Panda simulation and ROS 2 integration

- **Status:** Planned (not started).
- **Objective:** Build the real MuJoCo tabletop simulation owned by `sim_node`,
  ROS 2 Jazzy integration, simulated clock, robot/camera interfaces, and TF.
- **Dependencies:** Task 1 environment, pinned MuJoCo Menagerie Frank Panda,
  `embodied_interfaces`, `embodied_sim`, ROS 2 Jazzy `rclpy`, `rosgraph_msgs`,
  `sensor_msgs`, `tf2_ros`.
- **Expected deliverables:** Tabletop scenario fixture; `sim_node` single actuator
  owner; `/clock`, `/joint_states`, RGB/depth/camera_info topics; `use_sim_time`
  behavior; camera intrinsics/extrinsics/optical frame; TF hierarchy mapping
  actual MJCF bodies (`link0`, ...) to ROS frames including `panda_hand_tcp`;
  joint trajectory and gripper action execution; reset scenario service;
  activation only in eval_mode for privileged interfaces; headless rendering
  tests.
- **Acceptance criteria:** Deterministic sim time; 1000+ step stability; real RGB-D
  publication with aligned 32FC1 metric depth; single actuator ownership enforced;
  TF frames verified; no weld/teleport cheats; ROS integration tests; GPU optional.
- **README maintenance:** Required: update status/features/commands/interfaces.

## Task 3 — Kinematics, collision-aware motion planning and control

- **Status:** Planned (not started).
- **Objective:** Kinematics/Mink IK, isolated planning model, collision checking,
  OMPL motion planning, TOPPRA trajectory timing, and safety monitoring.
- **Dependencies:** Task 2 simulation state and interfaces; MuJoCo, Mink, OMPL,
  TOPPRA, SciPy, `embodied_motion`.
- **Expected deliverables:** `motion_service_node` debug/test wrapper; IK service;
  joint path planning service; planning scene update service; safety monitor and
  estop services; trajectory execution feedback; tests using perception-only
  planning scene inputs (no privileged state).
- **Acceptance criteria:** Isolated planning never mutates live sim; collision-
  aware paths respect joint limits; measured IK errors; velocity/acceleration
  limits; safety stop/cancel responsive; deterministic seeded tests; no MoveIt 2
  or ros2_control unless justified.
- **README maintenance:** Required.

## Task 4 — Open-vocabulary visual perception

- **Status:** Planned (not started).
- **Objective:** Event-driven CPU-capable perception with Grounding DINO Tiny and
  SAM 2.1 Hiera Tiny in isolated inference workers.
- **Dependencies:** Task 2 camera topics; Task 1 pinned models; Transformers,
  PyTorch CPU, OpenCV headless, `embodied_perception`.
- **Expected deliverables:** `perception_node`; `/perception/detect` action;
  inventory + targeted detection; debug image on demand; inference worker
  isolation/callback groups; resource profiles; model loading/unloading; schema-
  validated detection outputs.
- **Acceptance criteria:** Real detections/segmentations with measured latency and
  memory; no continuous camera-rate inference; no blocking of control/estop;
  CPU-only profile works; GPU optional; no training/fine-tuning; no ground truth
  inputs.
- **README maintenance:** Required.

## Task 5 — 3D scene understanding and spatial reasoning

- **Status:** Planned (not started).
- **Objective:** RGB-D reconstruction, object localization/tracking, spatial
  relation inference, and structured scene graphs.
- **Dependencies:** Tasks 2/4 outputs; Open3D CPU; NumPy; `embodied_scene`.
- **Expected deliverables:** `scene_node`; `/scene/update` action;
  `/scene/graph`; `/scene/markers`; `/scene/get_graph`; object frames from
  estimated poses; deterministic spatial relations under D9 convention.
- **Acceptance criteria:** Metric reconstruction; finite poses; tracking; scene
  graph schema; ambiguity candidate information preserved; no privileged pose
  leakage; visualization markers; tests.
- **README maintenance:** Required.

## Task 6 — Autonomous geometric manipulation skills

- **Status:** Planned (not started).
- **Objective:** Reusable ROS-independent grasp generation and manipulation skills.
- **Dependencies:** Tasks 2/3/5; `embodied_skills`.
- **Expected deliverables:** Geometric grasp synthesis; parameterized reach,
  grasp, pick, place, push, stack, release, retreat skills; `/skills/execute`
  action server; skill preconditions/outcome feedback.
- **Acceptance criteria:** Skills operate through legitimate robot/sensor state;
  no artificial live-scene attachment/teleportation; collision-aware motions;
  deterministic tests; measured skill success on fixture scenarios.
- **README maintenance:** Required.

## Task 7 — Local LLM task reasoning and symbolic planning

- **Status:** Planned (not started).
- **Objective:** Local Ollama/Qwen3 structured symbolic planning with deterministic
  validation, ambiguity handling, and repair.
- **Dependencies:** Task 5 scene graph; Ollama; Pydantic v2; `embodied_task_planning`.
- **Expected deliverables:** `task_planner_node`; `/planner/plan_task` action
  (`EXTRACT_QUERIES`, `PLAN`, `REPAIR`); schemas; catalog-only skill validation;
  deterministic ambiguity rejection/clarification; schema/semantic validation;
  plan repair; model selection/benchmark refinement (Qwen3-4B family tags verified).
- **Acceptance criteria:** LLM never emits executable code/raw commands; invalid
  plans rejected deterministically; ambiguity handled; CPU-only feasible; local
  endpoint only; latency/memory measured; no cloud/paid APIs.
- **README maintenance:** Required.

## Task 8 — Behavior tree execution and autonomous recovery

- **Status:** Planned (not started).
- **Objective:** Reactive behavior-tree executive with verification, cancellation,
  and bounded recovery.
- **Dependencies:** Tasks 3/4/5/6/7; py_trees or verified py_trees_ros bridge;
  `embodied_executive`.
- **Expected deliverables:** `executive_node`; `/executive/execute_instruction`
  action; `/executive/status`; behavior-tree supervision; reactive conditions;
  precondition checks; outcome verification; cancellation; bounded retries;
  targeted re-perception; alternative grasps; motion replanning; high-level plan
  repair; safe termination; optional `/bt/snapshot`.
- **Acceptance criteria:** Reactive recovery tested deterministically; criteria
  from Task 1 D8; no blocking inference; bounded runtime; no fake success.
- **README maintenance:** Required.

## Task 9 — Full-system integration and quantitative benchmarking

- **Status:** Planned (not started).
- **Objective:** Integrate full pipeline and execute defined benchmark protocol.
- **Dependencies:** Tasks 2–8; benchmark splits/profiles/families from Task 1;
  `embodied_eval`.
- **Expected deliverables:** `eval_node` (eval_mode only); privileged evaluator
  separated from autonomous paths; experiment runner; metrics computation;
  reporting; executed smoke/standard/extended benchmark results where feasible.
- **Acceptance criteria:** Disjoint development/held-out seeds respected; all
  metrics defined with denominators/units; results report sample size, failures,
  timeouts, configurations; ablations A1–A6 where feasible; no fabricated
  metrics; GPU/thermal safety respected.
- **README maintenance:** Required.

## Task 10 — Final hardening, documentation and project release

- **Status:** Planned (not started).
- **Objective:** Final hardening, complete docs, reproducibility audit, and
  create the final stable release directly from `main` (no development-branch
  merge required).
- **Dependencies:** Tasks 1–9; all CI checks green on `main`.
- **Expected deliverables:** Final documentation/README, security/hygiene audit,
  packaging/release notes, verified final release on `main`, final evidence
  report.
- **Acceptance criteria:** All tests/benchmarks reproducible; no secrets/weights/
  build artifacts committed; clean working tree; release created directly from
  `main` without history rewrite/force-push; README maintenance complete.
- **README maintenance:** Required.
