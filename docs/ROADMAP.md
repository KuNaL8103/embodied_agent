# Technical Roadmap — embodied_agent

This roadmap describes the project's validated capabilities and planned
technical features. Planned capabilities are not yet implemented.

## Status overview

| Capability area | Status |
| --- | --- |
| Environment, workspace scaffolding, interfaces, and dependency validation | **Validated** |
| Configurable tabletop simulation and ROS 2 integration | **Validated** |
| RGB-D calibration, TF2 hierarchy, trajectory and gripper controllers, contact safety, evaluation boundary utilities | **Validated** |
| Kinematics, collision-aware motion planning, and extended safety monitoring | Planned |
| Event-driven open-vocabulary perception workers | Planned |
| 3D scene understanding and spatial reasoning | Planned |
| Reusable geometric manipulation skills | Planned |
| Local LLM symbolic planning and deterministic validation | Planned |
| Reactive behavior-tree executive and autonomous recovery | Planned |
| Integrated evaluation and quantitative benchmarking | Planned |
| Release hardening and final documentation | Planned |

## Validated capabilities

### Environment and foundation

- Reproducible CPU-only Ubuntu 24.04 / ROS 2 Jazzy / Python 3.12 environment
  tooling, pinned dependencies, environment audit, venv/ROS module bridge, and
  localhost discovery configuration.
- Ten buildable ROS 2 packages under `src/`, including `embodied_interfaces`
  with compiled provisional v0 messages, services, and actions.
- Diagnostic `env_probe` node and validated CPU-only dependency checks for
  MuJoCo, Mink IK, OMPL, Grounding DINO Tiny, SAM 2.1 Hiera Tiny, Open3D,
  Ollama/Qwen3 structured output, py_trees, and TOPPRA timing.
- Configuration/resource profiles, static privileged-boundary architecture
  checks, benchmark seed splits/profiles/metric definitions, and GitHub Actions
  CI. All benchmark results remain **NOT RUN**.

### MuJoCo simulation and ROS 2 integration

- `embodied_sim` loads the pinned Menagerie Franka Panda and composes
  procedural tabletop scenes with seeded NumPy PCG64 scenario generation,
  non-overlap/workspace constraints, canonical hashing, deterministic resets,
  and reset-generation tracking.
- `sim_node` is the single live actuator owner: 0.002 s physics timestep,
  0.01 s control period, feedback-based arm trajectory controller,
  gripper controller (width/stall/effort semantics), contact monitoring,
  latched e-stop with safe hold, explicit safety reset, and clean shutdown.
- Implemented ROS 2 interfaces: `/clock`, `/joint_states`, `/tf`/`/tf_static`,
  RGB/depth/CameraInfo streams, `/diagnostics`, `/safety/status`,
  `/arm_controller/follow_joint_trajectory`,
  `/gripper_controller/gripper_cmd`, `/sim/reset_scenario`,
  `/safety/trigger_estop`, `/safety/reset`, and eval-mode-only
  `/sim_eval/get_ground_truth`.
- Calibrated 640×480 RGB-D camera with metric `32FC1` z-depth, verified
  camera/TF conventions, ≤1.504 mm noise-free back-projection error, and a
  dedicated latest-frame-only rendering worker with bounded queues.
- Isolated privileged evaluation boundary with runtime service gating, plus
  `embodied_eval` hashing, versioned JSONL trace recording, and evaluator
  client utilities.
- Controlled contact-physics validation fixture (ground-truth poses, test-only
  IK, real gripper contact) verified at 20/20 cubes and 20/20 cylinders via ROS
  actions with frozen thresholds, disclosed as non-autonomous.
- Genuine demonstrations: randomized tabletop scenes, calibrated RGB-D panel,
  ROS trajectory execution, and controlled gripper contact validation.

## Planned capabilities

### Kinematics, collision-aware motion planning, and safety monitoring

- Mink IK service, isolated MuJoCo planning model, collision checking, OMPL
  motion planning, TOPPRA trajectory timing, and extended independent safety
  monitoring beyond the simulation-node contact safety.

### Event-driven open-vocabulary perception workers

- Isolated Grounding DINO Tiny and SAM 2.1 Hiera Tiny inference workers,
  inventory and targeted detection actions, on-demand debug images, and
  resource-profile-aware model lifecycle.

### 3D scene understanding and spatial reasoning

- RGB-D reconstruction, object localization/tracking, spatial relation
  inference using the robot-base convention, and structured scene graphs with
  visualization markers derived from observations only.

### Reusable geometric manipulation skills

- Geometric grasp synthesis and parameterized reach, grasp, pick, place, push,
  stack, release, and retreat skills operating through validated robot and
  sensor interfaces without live-scene attachments or teleportation.

### Local LLM symbolic planning and deterministic validation

- Local Ollama/Qwen3 structured planning with schema/semantic validation,
  catalog-only skill requests, deterministic ambiguity handling, and plan repair.

### Reactive behavior-tree executive and autonomous recovery

- Behavior-tree supervision with cancellation, bounded retries, targeted
  re-perception, alternative grasps, motion/plan repair, and safe termination.

### Integrated evaluation and quantitative benchmarking

- Evaluation node, experiment runner, metrics computation, and execution of the
  defined smoke/standard/extended benchmark profiles with preserved failure
  evidence.

### Release hardening and documentation

- Reproducibility audit, packaging, final documentation, and stable release
  preparation.
