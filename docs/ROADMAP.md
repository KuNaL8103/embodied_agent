# Technical Roadmap — embodied_agent

This roadmap describes the project's validated foundation and planned technical
capabilities. Planned capabilities are not yet implemented; the current release
is a validated environment, interface, architecture, and dependency foundation.

## Status overview

| Capability area | Status |
| --- | --- |
| Environment, workspace scaffolding, interfaces, and dependency validation | **Validated** |
| Configurable tabletop simulation and ROS 2 integration | Planned |
| Kinematics, collision-aware motion planning, and safety monitoring | Planned |
| Event-driven open-vocabulary perception workers | Planned |
| 3D scene understanding and spatial reasoning | Planned |
| Reusable geometric manipulation skills | Planned |
| Local LLM symbolic planning and deterministic validation | Planned |
| Reactive behavior-tree executive and autonomous recovery | Planned |
| Integrated evaluation and quantitative benchmarking | Planned |
| Release hardening and final documentation | Planned |

## Validated foundation (current release)

Implemented and verified in the current repository:

- Reproducible CPU-only Ubuntu 24.04 / ROS 2 Jazzy / Python 3.12 environment
  tooling with pinned dependencies, environment audit, venv/ROS module bridge,
  and localhost discovery configuration.
- Ten buildable ROS 2 packages under `src/`, including `embodied_interfaces`
  with compiled provisional v0 messages, services, and actions.
- Diagnostic `env_probe` node proving `ros2 run` access to venv-only
  dependencies and clean ROS 2 pub/sub shutdown.
- Robot, simulation, perception, and resource-profile configuration with
  validation tests for `cpu_only`, `gpu_split`, and `gpu_full`.
- Static AST privileged-boundary checks with isolated positive/negative
  fixtures preventing autonomous packages from referencing privileged evaluator
  or simulator state.
- Evaluation architecture: deterministic disjoint development/held-out seeds,
  smoke/standard/extended profiles, 11 instruction families, metric definitions,
  and planned ablation configurations. All benchmark results remain **NOT RUN**.
- CPU-only dependency and functional validation for ROS 2 integration, MuJoCo +
  Franka Panda simulation/rendering, Mink IK, OMPL planning, Grounding DINO Tiny
  + SAM 2.1 Hiera Tiny inference, Open3D reconstruction, local Ollama/Qwen3
  structured output, py_trees behavior trees, and TOPPRA timing.
- GitHub Actions CI on `ros:jazzy-ros-base` covering lint/format, unit and
  architecture tests, ROS interface generation, `colcon build`/`colcon test`,
  integration tests, and lightweight CPU headless validation.

## Planned capabilities

### Configurable tabletop simulation and ROS 2 integration

- **Objective:** Build the MuJoCo tabletop simulation owned by `sim_node`,
  integrated with ROS 2 Jazzy simulation time, robot/camera interfaces, and TF.
- **Dependencies:** Validated environment, pinned MuJoCo Menagerie Franka Panda
  model, `embodied_interfaces`, `embodied_sim`, ROS 2 Jazzy `rclpy`,
  `rosgraph_msgs`, `sensor_msgs`, `tf2_ros`.
- **Expected deliverables:** Configurable tabletop scenario; `sim_node` as
  single actuator owner; `/clock`, `/joint_states`, RGB/depth/camera_info
  topics; `use_sim_time` behavior; camera intrinsics, extrinsics, and optical
  frame; mapping of actual MJCF bodies (`link0`, …) to ROS TF frames including
  `panda_hand_tcp`; joint trajectory and gripper action execution; scenario
  reset service; privileged evaluation interfaces enabled only in `eval_mode`;
  headless rendering tests.
- **Validation requirements:** Deterministic simulation time; 1000+ step
  stability; aligned `32FC1` metric RGB-D publication; enforced single actuator
  ownership; verified TF frames; no live-scene weld or teleportation; ROS
  integration tests; GPU optional.

### Kinematics, collision-aware motion planning, and safety monitoring

- **Objective:** Provide Mink-based inverse kinematics, an isolated planning
  model, collision checking, OMPL motion planning, TOPPRA trajectory timing, and
  safety monitoring.
- **Dependencies:** Simulation state and interfaces, MuJoCo, Mink, OMPL, TOPPRA,
  SciPy, `embodied_motion`.
- **Expected deliverables:** `motion_service_node` debug/test wrapper; IK
  service; joint path planning service; planning-scene update service; safety
  monitor and estop services; trajectory execution feedback; tests using only
  perception-derived planning-scene inputs.
- **Validation requirements:** Isolated planning never mutates live simulation;
  collision-aware paths respect joint limits; measured IK errors; validated
  velocity/acceleration limits; responsive safety stop/cancellation;
  deterministic seeded tests; no MoveIt 2 or `ros2_control` unless justified.

### Event-driven open-vocabulary perception workers

- **Objective:** Provide CPU-capable, event-driven perception with Grounding
  DINO Tiny and SAM 2.1 Hiera Tiny in isolated inference workers.
- **Dependencies:** Camera topics from simulation integration, pinned models,
  Transformers, PyTorch CPU, OpenCV headless, `embodied_perception`.
- **Expected deliverables:** `perception_node`; `/perception/detect` action;
  inventory and targeted detection stages; on-demand debug images; inference
  worker isolation and callback groups; resource-profile-aware model lifecycle;
  schema-validated detection outputs.
- **Validation requirements:** Real detections/segmentations with measured
  latency and memory; no continuous camera-rate inference; no blocking of
  control, safety, or estop paths; CPU-only profile works; GPU optional; no
  training/fine-tuning; no ground-truth inputs.

### 3D scene understanding and spatial reasoning

- **Objective:** Implement RGB-D reconstruction, object localization and
  tracking, spatial relation inference, and structured scene graphs.
- **Dependencies:** Camera and perception outputs, Open3D CPU, NumPy,
  `embodied_scene`.
- **Expected deliverables:** `scene_node`; `/scene/update` action;
  `/scene/graph`; `/scene/markers`; `/scene/get_graph`; object frames derived
  from estimated poses; deterministic spatial relations under the documented
  robot-base convention.
- **Validation requirements:** Metric reconstruction; finite poses; tracking;
  scene-graph schema conformance; ambiguity candidate information preserved; no
  privileged pose leakage; visualization markers; tests.

### Reusable geometric manipulation skills

- **Objective:** Implement geometric grasp generation and reusable,
  ROS-independent manipulation skills behind a thin ROS action interface.
- **Dependencies:** Simulation, motion, and scene capabilities;
  `embodied_skills`.
- **Expected deliverables:** Geometric grasp synthesis; parameterized reach,
  grasp, pick, place, push, stack, release, and retreat skills;
  `/skills/execute` action server; skill preconditions and outcome feedback.
- **Validation requirements:** Skills operate from legitimate robot/sensor state;
  no artificial live-scene attachment or teleportation; collision-aware motions;
  deterministic tests; measured skill success on controlled scenarios.

### Local LLM symbolic planning and deterministic validation

- **Objective:** Implement local Ollama/Qwen3 structured symbolic planning with
  deterministic schema/semantic validation, ambiguity handling, and plan repair.
- **Dependencies:** Scene graph output, Ollama, Pydantic v2,
  `embodied_task_planning`.
- **Expected deliverables:** `task_planner_node`; `/planner/plan_task` action
  (`EXTRACT_QUERIES`, `PLAN`, `REPAIR`); schemas; catalog-only skill validation;
  deterministic ambiguity rejection or clarification; schema and semantic
  validation; plan repair; model selection and latency/memory refinement.
- **Validation requirements:** LLM never emits executable code or raw commands;
  invalid plans rejected deterministically; ambiguity handled; CPU-only
  feasibility; local endpoint only; measured latency/memory; no cloud or paid
  APIs.

### Reactive behavior-tree executive and autonomous recovery

- **Objective:** Implement reactive behavior-tree execution with verification,
  cancellation, and bounded recovery.
- **Dependencies:** Motion, perception, scene, skill, and planning capabilities;
  py_trees or a verified `py_trees_ros` bridge; `embodied_executive`.
- **Expected deliverables:** `executive_node`; `/executive/execute_instruction`
  action; `/executive/status`; behavior-tree supervision; reactive conditions;
  precondition checks; outcome verification; cancellation; bounded retries;
  targeted re-perception; alternative grasps; motion replanning; high-level plan
  repair; safe termination; optional `/bt/snapshot`.
- **Validation requirements:** Reactive recovery verified deterministically; no
  blocking inference in control/safety paths; bounded runtime; no fabricated
  success conditions.

### Integrated evaluation and quantitative benchmarking

- **Objective:** Integrate the complete pipeline and execute the defined
  evaluation protocol with a separated evaluator.
- **Dependencies:** All functional capabilities; benchmark splits, profiles,
  families, and metrics from the current foundation; `embodied_eval`.
- **Expected deliverables:** `eval_node` available only in `eval_mode`;
  privileged evaluator separated from autonomous paths; experiment runner;
  metric computation; reporting; executed smoke/standard/extended benchmark
  results where hardware-feasible.
- **Validation requirements:** Disjoint development/held-out seeds respected;
  all metrics reported with denominators/units; sample sizes, failures,
  timeouts, and configurations recorded; planned ablations executed where
  feasible; no fabricated metrics; GPU/thermal safety respected.

### Release hardening and final documentation

- **Objective:** Finalize reproducibility audits, packaging, documentation, and
  a stable release.
- **Dependencies:** All validated capabilities; CI green on `main`.
- **Expected deliverables:** Final documentation and README, security/hygiene
  audit, packaging/release notes, verified final release on `main`, and final
  evidence report.
- **Validation requirements:** Reproducible tests/benchmarks; no secrets,
  weights, or build artifacts committed; clean working tree; release without
  history rewrite or force-push; documentation complete.
