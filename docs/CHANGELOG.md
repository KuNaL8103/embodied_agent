# Changelog

All notable changes to `embodied_agent` are documented in this file.

## [Unreleased] — MuJoCo simulation and ROS 2 integration

### Added

- **`embodied_sim` ROS-independent simulation core:** `configuration.py`
  loading/validating robot, simulation, camera, object library, scenario, and
  validation configuration; pinned Menagerie Franka Panda model mapping
  (`robot_model.py`); coordinate/camera transforms; procedural object library
  (cubes, blocks, cylinders, fruit-like spheres/capsules, hollow cups,
  containers, trays, obstacles, composite objects, collision-free visual target
  regions); deterministic NumPy PCG64 scenario generator with bounded rejection
  sampling and canonical hashing; XML scene composition without modifying pinned
  source assets.
- **Single-actuator-owner `SimWorld`:** live MuJoCo model/data ownership,
  deterministic reset with reset generations, canonical physical-state hashing,
  single live `data.ctrl` writer, verified joint/actuator mappings, feedback PI
  arm trajectory controller, parallel-jaw gripper controller with stall/timeout
  and force-limited command handling, contact classification/monitoring,
  safety state machine with latched e-stop and explicit reset gating, TF
  snapshots, robot/camera state snapshots, and anonymized diagnostics.
- **Calibrated RGB-D camera system:** configurable fixed external camera
  (`config/cameras.yaml`), 640×480 offscreen EGL rendering, direct NumPy ↔
  `sensor_msgs/Image` conversion (`rgb8`, `32FC1` metric z-depth in meters),
  CameraInfo intrinsics/distortion/alignment, background/invalid depth
  handling, optional noise/dropout (disabled by default), and a dedicated
  rendering worker thread with mirror `MjData`, latest-frame-only bounded
  queue, and reset-generation stale-frame dropping.
- **ROS 2 `sim_node`:** `/clock`, `/joint_states`, `/tf`, `/tf_static`,
  `/camera/color/image_raw`, `/camera/depth/image_raw`, color/depth
  `/camera/*/camera_info`, `/diagnostics`, `/safety/status`;
  `/arm_controller/follow_joint_trajectory` (`control_msgs/FollowJointTrajectory`)
  with validation, standard error codes, feedback, tracking tolerances,
  cancellation, concurrency rejection; `/gripper_controller/gripper_cmd`
  (`control_msgs/GripperCommand`) with reached/stall/timeout semantics;
  `/sim/reset_scenario`, `/safety/trigger_estop`, `/safety/reset`; and
  eval-mode-only `/sim_eval/get_ground_truth`.
- **Privileged evaluation boundary and evaluation utilities:** isolated
  `embodied_sim.privileged.GroundTruthProvider`, eval-mode service gating,
  `embodied_eval` canonical hashing, scenario/episode identity helpers,
  versioned JSONL `TraceRecorder` with resumable/interruption-safe episode
  evidence, and evaluator-side `GroundTruthClient`.
- **Bringup resources:** `embodied_bringup/launch/sim.launch.py` with scenario,
  seed, headless, viewer, eval_mode, rtf, camera_rate, camera resolution, and
  rviz arguments; optional RViz configuration (TF + camera images); package
  installation of configuration/scenario/launch/RViz resources.
- **Validation tooling and demonstrations:** isolated controlled contact-physics
  validation fixture and resumable batch runner
  (`scripts/validate_grasp_physics.py`), simulation performance measurement
  script, demonstration generator, and feature-based public media
  (`docs/media/randomized_tabletop_scenes.png`, `panda_rgb_depth.png`,
  `trajectory_execution.gif`, `gripper_contact_validation.gif`).
- **Tests:** unit tests for configuration, scenarios, transforms, trajectory
  validation/control, gripper mapping/controller, contact classification,
  safety, depth processing, rendering worker queues, and evaluation traces;
  headless simulation tests for model loading, stability, action-driven motion,
  invalid goals, gripper commands, e-stop/cancellation/reset, deterministic
  replay/reset hashing, TF hierarchy, RGB-D calibration (≤1.504 mm error),
  and physics fixture grasp/lift; ROS integration tests for topics, TF, QoS,
  actions, services, concurrency, cancellation, e-stop/reset, eval-mode gating,
  RGB-D publication, slow-rendering safety, and controlled shutdown; extended
  architecture checks for single actuator ownership, privileged import gating,
  fixture isolation, and no-object TF publication.

### Validated

- 10 ROS packages build; `colcon test` passes 22 tests; Ruff check/format pass.
- Root suites: 130 unit tests; 15 architecture tests; 17 simulation tests
  (12 non-render, 5 render); 11 integration tests (9 non-render, 2 render);
  all passed locally. Rendering tests require headless EGL and run locally;
  lightweight non-rendering simulation/integration suites run in CI.
- RGB-D calibration: max noise-free back-projection error 1.504 mm (target
  ≤ 2 mm), rendered depth error ≤ 0.0002 mm, RGB–depth marker alignment verified
  on 1716 pixels.
- Controlled contact-physics validation (frozen thresholds): calibration
  5/5 cubes and 5/5 cylinders (direct fixture); final validation 20/20 cubes
  (development seeds 1021–1040) and 20/20 cylinders (seeds 1041–1060) through
  real ROS actions/services; actual lift heights 0.1496–0.1506 m (cube) and
  0.1468–0.1485 m (cylinder); 1.0 s hold retained; safety nominal throughout.
- Measured CPU-only performance: physics timestep 0.002 s; control period
  0.01 s sim; ROS wall control frequency ~99.4 Hz at rtf=1; control jitter mean
  ≤0.30 ms; 640×480 RGB-D rendering ~171 ms mean; 1 Hz camera publication
  achieved at 640×480 and 2 Hz at 320×240 with zero render failures/backlog;
  e-stop latency ~12.7–14.0 ms and cancellation ~19.4–20.2 ms with camera active.
- GitHub Actions CI workflow updated to run lightweight non-rendering
  simulation tests in addition to lint, unit/architecture, build, colcon,
  integration, and Mink/OMPL/py_trees/TOPPRA checks.

### Known limitations

- Autonomous perception, scene graph, planning, skills, LLM planner, executive,
  and benchmark runner nodes remain planned; no benchmark episodes executed.
- CPU-only software EGL rendering limits sustained 640×480 RGB-D camera
  throughput to roughly 5–6 Hz upper bound; default conservative rate is 1 Hz
  (2 Hz verified at 320×240). Rendering increases CPU usage; control jitter
  remains sub-millisecond mean/millisecond-scale max at 1–2 Hz.
- Interactive WSLg GLFW viewer remains unavailable (headless EGL path verified);
  RViz displays TF/camera images without robot meshes due to unavailable
  dedicated Franka description package.
- Grasp validation uses an isolated privileged fixture with known object poses
  and test-only IK — not autonomous perception-guided manipulation; one target
  object per validation scenario with bounded yaw randomization.
- Simulation safety is not hardware-certified; contact thresholds are
  simulation-specific. Privileged isolation is an architectural boundary with
  static and runtime checks, not a security sandbox.
- GPU execution and CPU thermal telemetry remain unvalidated/unavailable.

## [0.1.0] - 2026-12-16 — Validated foundation release

Initial public foundation for the training-free language-guided robotic
manipulation framework.

### Added

- Repository hygiene and project documentation: Apache-2.0 `LICENSE`, `.gitignore`,
  `README.md`, `pyproject.toml`, architecture/setup/interfaces/testing/benchmark/
  troubleshooting/roadmap documentation, and small synthetic validation images
  under `docs/media/`.
- Reproducible environment tooling: `scripts/audit_env.sh`,
  `scripts/setup_env.sh`, `scripts/env.sh`, `scripts/run_tests.sh`,
  `scripts/fetch_assets.sh`, and `scripts/download_models.sh`.
- Pinned Python requirements under `requirements/` for Ubuntu 24.04 / Python 3.12
  / ROS 2 Jazzy: MuJoCo 4.0.1, Mink 1.4.0, OMPL 2.0.3, TOPPRA 0.6.11,
  Transformers 4.57.6, PyTorch 2.6.0+cpu, TorchVision 0.21.0+cpu, Open3D CPU
  0.20.0, Pydantic 2.14.4, py_trees 2.6.0, and related libraries.
- ROS 2 Jazzy colcon workspace with 10 packages under `src/`:
  `embodied_interfaces` (`ament_cmake`/`rosidl`) and `ament_python` packages
  `embodied_sim`, `embodied_motion`, `embodied_perception`, `embodied_scene`,
  `embodied_skills`, `embodied_task_planning`, `embodied_executive`,
  `embodied_bringup`, and `embodied_eval`.
- Provisional v0 custom interfaces: 6 messages, 8 services (including an
  evaluation-only `GetGroundTruth` service), and 5 actions.
- Diagnostic `env_probe` node demonstrating `ros2 run` access to venv-only
  Pydantic through the project environment bridge.
- YAML configuration for robot, simulation, perception, and resource profiles
  (`cpu_only`, `gpu_split`, `gpu_full`) with schema/rule validation helpers and
  tests.
- Dependency and functional validation scripts covering ROS 2 integration,
  MuJoCo Franka Panda simulation and RGB-D rendering, Mink IK, OMPL motion
  planning, Grounding DINO Tiny + SAM 2.1 Hiera Tiny CPU inference, Open3D RGB-D
  reconstruction, local Ollama/Qwen3 structured output, py_trees behavior trees,
  and TOPPRA trajectory timing, plus result aggregation/reporting helpers.
- AST-based privileged-state boundary architecture tests with isolated,
  documented positive/negative fixtures.
- Benchmark architecture: disjoint development/held-out seeds, smoke/standard/
  extended episode profiles, 11 instruction families, metric definitions, and
  planned ablation configurations. All benchmark results remain **NOT RUN**.
- GitHub Actions CI workflow on official `ros:jazzy-ros-base` container covering
  Ruff lint/format, unit and architecture tests, ROS interface generation,
  `colcon build`, `colcon test`, test-result reporting, ROS integration tests,
  and lightweight CPU headless validation.

### Validated

- All 10 ROS 2 packages build; custom interfaces generate and are queryable via
  `ros2 interface show`; `colcon test` passes package tests.
- GitHub Actions CI passes on `main` with CPU-only execution and no model weight
  downloads in CI.
- Environment audit records WSL2 Ubuntu 24.04.4, Python 3.12.3, ROS 2 Jazzy,
  NumPy 1.26.4 ABI baseline, RTX 4050 Laptop 6 GiB GPU, headless EGL rendering,
  unavailable CPU thermal telemetry, and user-local Ollama 0.40.22.
- Functional validation passed for CPU-only ROS/Python integration, MuJoCo
  Franka Panda physics/rendering, Mink IK, OMPL RRT-Connect, Grounding DINO Tiny
  + SAM 2.1 inference, Open3D reconstruction, schema-guided local LLM symbolic output, py_trees
  behavior trees, and TOPPRA trajectory timing.

### Known limitations

- Functional robotics nodes (`sim_node`, safety, perception, scene, motion,
  skills, planner, executive, evaluation) are planned but not implemented; this
  release provides the validated foundation, package scaffolds, and compiled
  provisional interfaces only.
- CPU thermal telemetry is unavailable; GPU-heavy workloads were not run.
- GPU-accelerated PyTorch/inference is specified in optional requirement files
  but was not installed or validated; CPU-only profile was validated.
- Optional WSLg GLFW interactive viewer probe timed out (headless EGL rendering
  validated); `py_trees_ros` requires an admin apt install; no dedicated
  `franka_description` package was found; OMPL 2.0.3 emits benign shutdown leak
  diagnostics; Ruckig was evaluated then removed after selecting TOPPRA; SAM 2.1
  emits a model-type warning through Transformers while producing valid masks.
- All benchmark results are **NOT RUN**; no quantitative manipulation
  performance is claimed.
