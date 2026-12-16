# Architecture — embodied_agent

This document defines the current architecture baseline, its non-negotiable
constraints, and the planned end-to-end pipeline. **Only the validated foundation
is implemented in the current release**: package scaffolds, provisional v0 ROS
interfaces, environment tooling, architecture boundary checks, benchmark
definitions, and dependency validation. Autonomous manipulation, perception
integration, planning, and behavior-tree execution are **planned**, not yet
implemented.

## 1. System context

Training-free language-guided robotic manipulation using local/pretrained
foundation models, MuJoCo simulation, ROS 2 Jazzy, and a Franka Panda arm:

```mermaid
flowchart TB
    U[Natural-language instruction] --> P[Local LLM symbolic planner\nQwen3 via Ollama]
    P --> V[Deterministic schema + semantic validator]
    V --> BT[Behavior-tree executive]
    BT --> SK[Reusable manipulation skills]
    BT --> PER[Event-driven perception\nGrounding DINO + SAM 2.1]
    PER --> SC[3D scene graph\nRGB-D Open3D + tracking]
    SC --> BT
    SC --> PL[Motion planning\nMink IK + OMPL + TOPPRA]
    PL --> SIM[MuJoCo Franka Panda simulation\nROS 2 Jazzy]
    SIM --> BT
    SIM -. privileged only in eval_mode .-> EVAL[Independent evaluator]
```

Target operating system: Ubuntu 24.04 LTS, Python 3.12, ROS 2 Jazzy.
Primary validated foundation: **CPU-only**. GPU acceleration is optional and
must be explicitly enabled by a resource profile.

## 2. End-to-end pipeline (planned)

```mermaid
flowchart LR
    NL[Instruction] --> Q[Object-query extraction]
    Q --> RGBD[Event-driven RGB-D capture]
    RGBD --> DET[Grounding DINO Tiny detection]
    DET --> SEG[SAM 2.1 Hiera Tiny segmentation]
    SEG --> PC[Open3D metric reconstruction]
    PC --> LOC[Localization and tracking]
    LOC --> SG[Structured spatial scene graph]
    SG --> LLM[Local LLM symbolic planning]
    LLM --> VAL[Deterministic validation]
    VAL --> BT[Behavior-tree execution]
    BT --> GRASP[Geometric grasp synthesis]
    GRASP --> IK[Mink IK]
    IK --> MP[OMPL collision-aware planning]
    MP --> TP[TOPPRA trajectory timing]
    TP --> EXEC[Feedback trajectory execution]
    EXEC --> VER[Outcome verification]
    VER -->|failure| REC[Recovery / targeted re-perception / replanning]
    REC --> PER2[Event-driven perception]
    VER -->|success| DONE[Instruction complete]
```

The LLM never emits executable code, shell commands, raw actuator commands, or
joint trajectories. It may only produce JSON conforming to a schema that
references supported catalog skills and semantics; deterministic validation and
simulation/control safety checks remain authoritative.

## 3. ROS 2 computation graph (planned; interfaces provisional v0)

```mermaid
flowchart TB
    SIM[sim_node\nsingle actuator owner] -->|/clock| ALL[Nodes with use_sim_time=true]
    SIM -->|/joint_states| SAFE[safety_monitor_node]
    SIM -->|/joint_states| MOT[motion_service_node]
    SIM -->|/camera/*| PER[perception workers]
    SAFE -->|/safety/status| BT[executive_node]
    PER -->|/scene/graph via scene/update| SCN[scene_node]
    SCN -->|/scene/graph| BT
    SCN -->|/scene/graph| PLN[task_planner_node]
    PLN -->|/planner/plan_task| BT
    BT -->|/skills/execute| SKL[skill_server_node]
    SKL -->|SolveIK / PlanJointPath| MOT
    MOT -->|FollowJointTrajectory| SIM
    SKL -->|GripperCommand| SIM
    BT -->|/executive/status| UI[CLI / visualization]
    EVAL[eval_node\neval_mode only] -.->|/sim_eval/* privileged| SIM
```

Full topic/service/action tables are in [INTERFACES.md](INTERFACES.md).
`motion_service_node` is a debug/test wrapper over motion libraries, not an
independent actuator owner.

Node implementation status:

| Node | Current status |
| --- | --- |
| `sim_node` | Planned; package scaffold only |
| `safety_monitor_node` | Planned; package scaffold only |
| `perception_node` | Planned; package scaffold only |
| `scene_node` | Planned; package scaffold only |
| `motion_service_node` | Planned; package scaffold only |
| `skill_server_node` | Planned; package scaffold only |
| `task_planner_node` | Planned; package scaffold only |
| `executive_node` | Planned; package scaffold only |
| `eval_node` | Planned; package scaffold only; `embodied_eval` scaffold only |
| `env_probe` (diagnostic) | **Implemented & verified** in `embodied_bringup`; environment test node only, not robotics functionality |

## 4. Package boundaries and responsibilities

| Package | Build type | Responsibility | Current status |
| --- | --- | --- | --- |
| `embodied_interfaces` | `ament_cmake` + `rosidl` | Custom messages/services/actions (v0 provisional) | **Implemented & compiled** |
| `embodied_sim` | `ament_python` | MuJoCo simulation, scenario generation, robot interface, camera rendering, simulation time, actuator ownership, privileged evaluation boundary | Scaffold |
| `embodied_motion` | `ament_python` | Kinematics, Mink IK, perception-derived planning scene, collision checks, motion planning, trajectory timing, safety monitoring | Scaffold |
| `embodied_perception` | `ament_python` | Grounding DINO/SAM 2.1 integration, inference workers, image processing, detection/segmentation outputs | Scaffold |
| `embodied_scene` | `ament_python` | RGB-D reconstruction, 3D localization, tracking, geometric estimation, spatial relations, structured scene graphs | Scaffold |
| `embodied_skills` | `ament_python` | Geometric grasp synthesis and reusable manipulation skills | Scaffold |
| `embodied_task_planning` | `ament_python` | Local LLM client, structured schemas, referring-expression handling, deterministic validation, plan repair | Scaffold |
| `embodied_executive` | `ament_python` | Behavior-tree execution, task supervision, recovery, cancellation, outcome verification | Scaffold |
| `embodied_bringup` | `ament_python` | Launch files, system config, visualization, future CLI; environment probe diagnostic node | Scaffold + verified `env_probe` |
| `embodied_eval` | `ament_python` | Independent benchmark evaluation, privileged verification, metrics, experiment runner, reporting | Scaffold |

## 5. Architectural decisions

Each decision has a stable identifier.

### D1 — Single actuator owner

- **Decision:** `sim_node` (or its designated simulation/controller component)
  exclusively owns MuJoCo physics, stepping, rendering, joint trajectory
  execution, gripper control, and contact monitoring. Only this component writes
  live actuator commands.
- **Motivation:** Eliminate competing writers and race conditions between
  planning, skills, and simulation.
- **Consequences:** All other components interact through validated ROS 2
  interfaces; logging/debugging cannot command actuators directly.
- **Limitation:** `sim_node` is not implemented yet; ownership is recorded
  in `config/simulation.yaml` and interfaces are provisional.

### D2 — Simulation time

- **Decision:** All simulation/relevant nodes use `use_sim_time=true`.
  `sim_node` publishes `/clock` (target ~100 Hz sim time) and consistent
  timestamps for RGB, depth, robot state, and transforms. Inference latency and
  computation time are measured separately using wall-clock timers. The arm holds
  a safe position while expensive inference executes.
- **Motivation:** Deterministic replay and consistent temporal alignment between
  sensor observations and control.
- **Consequences:** The simulation integration must publish `/clock` before nodes start; tests must
  distinguish sim-time rates from wall-clock latency.
- **Limitation:** Only the configuration contract and conventions currently exist.

### D3 — Event-driven perception

- **Decision:** Foundation-model inference does not run continuously at camera
  frame rate. Perception runs at task start, after relevant manipulation
  actions, when observations are stale, after relevant execution failures, and
  when verification/recovery requires fresh observations. Planned stages:
  (1) inventory pass with configurable category vocabulary; (2) targeted
  detection with referring expressions validated against a schema.
- **Motivation:** CPU-only feasibility on a laptop and bounded latency.
- **Consequences:** Perception latency is on-demand and must be measured per
  trigger; stale observations require explicit invalidation.
- **Limitation:** Only the event-driven configuration/schema is currently defined.

### D4 — Independent planning state

- **Decision:** Collision-aware motion planning operates on an isolated MuJoCo
  planning model constructed from known static workspace geometry, estimated
  object geometry, perception-derived object poses, and legitimate robot joint
  state. Planning never mutates live simulation state. A candidate carried object
  may be attached only in the isolated planning model for collision checking;
  this is never an artificial attachment/weld in live simulation.
- **Motivation:** Keep live simulation untouched by planning queries and keep
  autonomous planning free of privileged simulator state.
- **Consequences:** Planning state updates must flow through
  `/motion/update_planning_scene` using perception-derived scene graph data.
- **Limitation:** Planned for the motion-planning and scene-understanding integrations; the current release defines the boundary.

### D5 — Reusable manipulation skills

- **Decision:** Manipulation skills are reusable, parameterized, ROS-independent
  core algorithms behind a thin ROS action interface (`/skills/execute`).
  Planned catalog: reach, grasp, pick, place, push, stack, release, retreat.
  The LLM can request only catalog skills.
- **Motivation:** Deterministic, testable skill logic decoupled from LLM output
  and middleware.
- **Consequences:** Unknown skill identifiers are rejected deterministically.
- **Limitation:** Skill algorithms are planned; only the action interface
  skeleton exists in the current release.

### D6 — Deterministic ambiguity handling

- **Decision:** Detect ambiguous referring expressions deterministically. If
  multiple candidates match and the instruction does not sufficiently
  distinguish them, request clarification or safely reject the instruction; do
  not trust the LLM alone to resolve ambiguity.
- **Motivation:** Avoid confidently executing an unintended action.
- **Consequences:** Planning needs candidate sets and deterministic matching
  rules; clarification surfaces through `ExecuteInstruction.Result`.
- **Limitation:** Planned for the local LLM planning integration.

### D7 — Privileged-state isolation

- **Decision:** Define three access boundaries:
  - **Tier 1 — Autonomous components:** may use camera-derived observations,
    estimated geometry, and legitimate robot proprioception only.
  - **Tier 2 — Simulation and low-level control:** may access physics state and
    actuator feedback required for simulation, control, and safety.
  - **Tier 3 — Independent evaluator:** may access privileged simulator object
    state solely for benchmark evaluation.
- Privileged evaluation interfaces exist only when `eval_mode` is explicitly
  enabled. Exact object poses, hidden identities, ground-truth masks, and
  task-success answers must never be fed into autonomous planning/perception.
- **Motivation:** Prevent ground-truth leakage and invalid benchmark claims.
- **Consequences:** Autonomous packages (`embodied_motion`, `embodied_perception`,
  `embodied_scene`, `embodied_skills`, `embodied_task_planning`,
  `embodied_executive`) are statically checked by
  `tests/architecture/test_privileged_boundary.py` in the current release. `GetGroundTruth`
  is declared in `embodied_interfaces` but its server may only exist in eval mode.
- **Limitation:** The current release has static AST tests only; runtime ROS
  graph/service gating audits must be added with live nodes.

### D8 — Reactive behavior-tree execution

- **Decision:** The executive uses behavior trees (py_trees; thin custom ROS
  bridge unless `py_trees_ros` is verified) supporting reactive condition
  monitoring, skill precondition checks, outcome verification, cancellation,
  bounded retries, targeted re-perception, alternative grasps, motion replanning,
  high-level task replanning, and safe termination.
- **Motivation:** Composable, inspectable reactive execution with bounded failure
  handling.
- **Consequences:** `py_trees_ros` is not installed by default (requires admin
  apt install); the design allows a thin custom ROS bridge. The current release
  validates `py_trees==2.6.0` statuses/ticks.
- **Limitation:** The executive tree is planned.

### D9 — Spatial reference convention

- **Decision:** Directional language uses the robot-base reference frame
  (`panda_link0` planned ROS frame; see compatibility note):
  - positive x: forward, away from robot
  - positive y: left
  - positive z: up
  - left/right correspond to positive/negative y
  - "in front of" means closer to the robot under this documented convention
  - "behind" means farther from the robot
- **Motivation:** Explicit, reproducible semantics independent of camera view.
- **Consequences:** Stored in `config/robot.yaml` and validated by tests.
- **Limitation:** Scene-understanding and planner inputs must include this frame/convention explicitly.

### D10 — RGB-D convention

- **Decision:** Depth images use `32FC1` encoding in metric units (meters),
  aligned with the corresponding RGB observation. Document camera intrinsics,
  optical frame, extrinsics, depth semantics, invalid depth handling, and
  optional noise/dropout. Prefer direct `sensor_msgs/Image` to NumPy conversion
  rather than adding `cv_bridge` ABI risk.
- **Motivation:** Prevent scale/alignment ambiguity and avoid unnecessary ABI
  dependencies.
- **Consequences:** Current validation proves metric back-projection using
  MuJoCo depth and a synthetic fixture camera; the simulation integration will
  implement production camera publishing.
- **Limitation:** Production camera calibration/extrinsics are finalized with
  production camera integration.

### D11 — Inference isolation

- **Decision:** Foundation-model and LLM inference must not block physics,
  robot control, safety monitoring, emergency stop, or action cancellation.
  Use isolated inference workers and appropriate ROS callback groups.
- **Motivation:** CPU/GPU inference latency can be tens of seconds on a laptop;
  blocking the control loop is unsafe.
- **Consequences:** Resource profiles enforce sequential residency/GPU release;
  Current dependency validation measures inference separately from control dependencies.
  Future architecture may use isolated worker processes if shared-venv
  dependencies ever conflict.
- **Limitation:** Runtime worker separation is implemented with perception,
  planning, and executive integrations.

### D12 — Minimal dependency architecture

- **Decision:** Prefer direct MuJoCo, Mink, and OMPL integration. Do not add
  MoveIt 2, `ros2_control`, redundant model pipelines, or unnecessary
  middleware unless a documented engineering requirement justifies them.
- **Motivation:** Lower complexity and dependency surface for a reproducible
  CPU-capable framework.
- **Consequences:** No MoveIt 2/ros2_control is added in the current foundation; TOPPRA selected
  as the single trajectory-timing dependency; `open3d-cpu` selected; headless
  OpenCV.
- **Limitation:** Direct integration components are implemented with future
  functional integrations.

## 6. Control loop and inference isolation (planned)

- Physics loop runs inside `sim_node` at the MuJoCo timestep; safety monitor
  evaluates joint/velocity/limit faults and estop independently.
- Actions are executed in bounded callback groups; long-running inference runs
  in separate workers/executors (or processes) using the `cpu_only`, `gpu_split`,
  or `gpu_full` resource profiles. `gpu_split` permits one resident GPU model at
  a time and requires memory release after inference.
- Expensive perception/LLM calls hold the arm in a safe posture and publish
  status/heartbeat; cancellation and estop paths never wait on model inference.

## 7. Safety architecture (planned; current foundations)

- `safety_monitor_node` will monitor joint limits, velocities, following error,
  collisions, and resource/thermal guards (`/safety/status`), and expose
  `/safety/trigger_estop` and `/safety/reset` services.
- Validation scripts bound runtime, terminate subprocesses,
  unload local LLM model after inference, and record memory/GPU/thermal
  observations. No prolonged GPU stress or benchmark workload was executed.
- LLM output is never directly executable; deterministic validation, skill
  preconditions, collision checks, and simulation constraints are authoritative.
- Future work must not add live-scene weld constraints or teleport objects to
  fake manipulation success.

## 8. Recovery architecture (planned)

Recovery is reactive and bounded: behavior-tree conditions detect failures;
targeted re-perception refreshes scene state; motion replanning and alternative
grasp generation are attempted within retry budgets; high-level replanning can
request `PlanTask` mode `REPAIR`; all paths support cancellation and safe
return/termination. The current release verifies only the underlying behavior-tree library.

## 9. Compatibility-driven deviations and verified findings

1. **Menagerie names vs planned TF names:** The pinned Franka Panda MJCF
   (`franka_emika_panda/panda.xml`, commit
   `c78175e250ba36b0c131b8886bdce64eb77bb22a`, Apache-2.0) uses bodies
   `link0`..`link7`, `hand`, `left_finger`, `right_finger`; joints `joint1`..`joint7`,
   `finger_joint1`, `finger_joint2`; actuators `actuator1`..`actuator8`
   (actuator8 drives tendon `split`); keyframe `home`. It does **not** define
   `panda_link0`, `panda_hand_tcp`, or ROS TF frames. The planned simulation
   integration must add/map the documented TF hierarchy and TCP site; the Mink
   validation uses the real body frame `hand`.
2. **ROS Python / venv interaction:** `colcon`/`ament_python` installed scripts
   have `#!/usr/bin/python3` shebangs. Activating `.venv` alone was insufficient:
   `ros2 run` failed to import venv-only `pydantic`. Solution: `scripts/env.sh`
   prepends only `.venv/lib/python3.12/site-packages` to `PYTHONPATH`,
   sets `PYTHONNOUSERSITE=1` (hiding `~/.local`), and keeps NumPy as the system
   apt `1.26.4` build to avoid ABI conflicts. Proven by `env_probe` via `ros2 run`.
   Isolated inference worker processes remain a documented fallback if conflicts
   appear later.
3. **Local Python shadowing:** On the audited WSL2 host, `~/.local/bin/python3.12`
   (uv-managed) appeared before `/usr/bin` and caused CMake to select the wrong
   Python unless the project venv was active. `source scripts/env.sh` before
   `colcon build` resolves this; documented in TROUBLESHOOTING.
4. **Trajectory timing selection:** TOPPRA `0.6.11` and Ruckig `0.19.4` both
   import and run on Python 3.12. TOPPRA is selected for path time
   parameterization of geometric paths. Using `ParametrizeConstAccel` is required
   for the smoke test limit check (the default `ParametrizeSpline` overshot the
   test acceleration limit); final timing design continues in the motion-planning
   integration.
5. **Open3D headless:** `open3d-cpu==0.20.0` selected; points, outlier removal,
   and plane segmentation work headlessly; no GUI required.
6. **py_trees_ros:** Not importable in the non-admin environment (apt candidate
   `ros-jazzy-py-trees-ros` exists). `py-trees==2.6.0` verified. The behavior-tree
   executive integration will use a thin custom ROS bridge unless the ROS
   package is installed and verified.
7. **Rendering backend:** `MUJOCO_GL=egl` rendered genuine RGB and depth in WSL2
   using Mesa `llvmpipe` (software rasterizer). `libOSMesa` is absent. The
   optional interactive GLFW viewer probe timed out under WSLg and was terminated;
   headless offscreen rendering is unaffected. GPU-accelerated rendering was not
   required/validated in the current validation.
8. **CPU-only foundation validation:** `torch==2.6.0+cpu` and
   `torchvision==0.21.0+cpu` installed; Grounding DINO Tiny and SAM 2.1 Hiera Tiny
   ran genuine CPU inference; `torch.cuda.is_available()` was false. CUDA wheel
   specifications exist for future optional GPU profiles but were not installed or
   validated in the current validation.
9. **Local LLM:** Ollama `0.40.22` installed user-locally (no sudo). Qwen3-4B
   tags (`qwen3:4b`, `4b-instruct`, etc.) were verified available; the compact
   `qwen3:1.7b` was pulled for CPU smoke testing and produced a Pydantic-valid
   symbolic action with `think: false` and `num_gpu: 0`, `size_vram == 0`. Final
   model choice and tuning are planned for the local LLM planning integration.
10. **RViz Franka description:** No dedicated `franka_description` ROS package
    was found in the configured apt cache/installed packages; MoveIt sample
    resources are not adopted (D12). This optional visualization gap does not
    block the current foundation; the simulation integration can document a
    TF/URDF mapping if needed.
11. **No MoveIt 2 / ros2_control:** Deliberately excluded per D12.

## 10. Proposed vs implemented (current release)

| Area | Proposed | Implemented & verified |
| --- | --- | --- |
| ROS packages | 10 packages | 10 buildable scaffolds + compiled v0 interfaces |
| ROS nodes | 9 functional nodes | None of the 9; only diagnostic `env_probe` |
| Simulation | MuJoCo Franka Panda environment | Model loading, 1000-step finite sim, RGB-D offscreen rendering + optional viewer probe |
| Kinematics | Mink IK | Reachable offset IK solve with measured errors |
| Motion planning | OMPL collision-aware | 7-DOF RRT-Connect smoke with invalid region |
| Timing | TOPPRA or Ruckig | Both evaluated; TOPPRA selected & verified |
| Perception | Grounding DINO + SAM 2.1 | Real CPU inference on rendered tabletop scene |
| Scene | RGB-D reconstruction + spatial graph | Open3D back-projection, outlier removal, plane segmentation; no scene graph node |
| LLM planning | Local Qwen3 structured planner | Ollama + Pydantic schema smoke only |
| Executive | py_trees reactive BT | py_trees 2.6.0 tree/status smoke only |
| Benchmarking | Profiles/splits/metrics | Definitions only; all results NOT RUN |
| CI | GitHub Actions | Configured; status verified in final report |
