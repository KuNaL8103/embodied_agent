# Changelog

All notable changes to `embodied_agent` are documented in this file.

## [Unreleased] — Kinematics, collision-aware motion planning, and safety supervision

### Added

- **`embodied_motion` kinematics and Mink IK:** isolated Menagerie Panda model
  with verified seven-joint mappings/limits/TCP `panda_hand_tcp`; forward
  kinematics with normalized quaternion/rotation; 6×7 world-frame TCP Jacobians
  validated against finite differences including near-limit/near-singular
  configurations; deterministic multi-restart Mink 1.4.0 differential IK
  (`FrameTask` on hand frame transformed to TCP target, `ConfigurationLimit`,
  `VelocityLimit`, `PostureTask`, optional self-collision avoidance limit, DAQP,
  candidate ranking/collision filtering, independent FK residual verification,
  typed failures); collision-aware Cartesian straight-line approach/retreat with
  sequential IK, joint continuity/limits, per-segment validation, and partial
  path labeling.
- **Isolated planning scene and collision checker:** `PlanningScene` owns its
  own MuJoCo `MjModel`/`MjData` built from the pinned Panda + known static table
  geometry + explicit typed collision objects (box/OBB/sphere/cylinder with
  frame, orientation, padding, uncertainty, timestamp, provenance, metadata);
  add/update/remove/replace/clear, atomic updates, versioning, reset generation,
  snapshots, allowed-contact policies, and isolated carried-object attachment.
  Distance-query collision checking covers robot self (adjacent parent-child
  exclusions only), robot-table/obstacle, gripper-obstacle, carried-environment
  and carried-unintended-robot clearances, intermediate-state path validation,
  minimum clearance, narrow scoped allowed contacts, and attach/detach duplicate
  prevention.
- **Motion planners:** official OMPL 2.0.3 `RRTConnect` in 7-D joint space with
  conservative internal validity resolution, shared planning deadline across
  pose-IK candidates, deterministic seeded shortcutting revalidated
  independently, lifecycle cleanup, typed failure reasons, and consistent
  direct-interpolation baseline using equivalent scene/margins/policies/
  resolution/goal/post-validation; owns success/failure metadata including
  path length, waypoint count, validity checks, minimum sampled clearance, and
  IK candidate details.
- **TOPPRA timing and controller compatibility:** TOPPRA 0.6.11
  `ParametrizeConstAccel`/`seidel` with spline resampling/retry and collision
  revalidation, dense limit checks, conservative uniform time scaling for
  discretized and controller-interpolated limits. `embodied_sim` arm controller
  supports optional point velocities/accelerations with cubic Hermite
  interpolation (zero-velocity points reproduce historical smoothstep exactly);
  independent `TrajectoryValidator` checks ordering/dimensions/finite values/
  timestamps/limits/start/end/timing/collisions/scene version/reset generation
  and controller-reference samples at 5 ms.
- **ROS trajectory executor:** reusable asynchronous `FollowJointTrajectory`
  client with availability check, pre-execution validation, stale
  start/scene/reset rejection, explicit tighter settling goal tolerance,
  desired/actual feedback tracking monitoring, tracking-error cancellation,
  wall/simulation watchdogs, cancellation, e-stop/reset awareness, and
  structured outcomes/metrics (`SUCCEEDED`, `GOAL_REJECTED`,
  `INVALID_TRAJECTORY`, `STALE_START`, `SCENE_CHANGED`, `TRACKING_ERROR`,
  `TIMEOUT`, `CANCELLED`, `ESTOPPED`, `COLLISION`, `RESET`,
  `SERVER_UNAVAILABLE`, `STATE_STALE`).
- **Independent safety monitor:** `safety_monitor_node` separate ROS process
  observing `/joint_states`, `/clock`, `/safety/status`, `/diagnostics`; joint
  position/velocity limits, nonfinite/malformed/stale/missing state, clock
  stalls, unexpected contact/safety faults, controller/simulation faults, TCP
  workspace bounds; startup/reset grace, warning/sustained/immediate policies,
  latching, retry, separate `/safety/monitor_status` and
  `/motion/safety_monitor/diagnostics`, calls authoritative
  `/safety/trigger_estop`; explicit reset required.
- **ROS motion services and bringup:** `/motion/solve_ik`,
  `/motion/plan_joint_path`, `/motion/update_planning_scene` with bounded
  concurrency (`max_concurrent_plans=2`), atomic scene updates, scene/reset
  version freshness, structured failure reasons, and no privileged-service
  access; extended `.srv` definitions; `embodied_bringup/launch/motion.launch.py`
  launching simulation, monitor, and services with `eval_mode=false` default;
  `sim.launch.py` gains `config_dir`; installed motion/safety configuration and
  console scripts.
- **Configuration:** `config/motion.yaml` (table geometry, clearances, IK,
  Cartesian, OMPL, TOPPRA, executor, services) and `config/safety.yaml`
  (topics/service, tolerances, workspace bounds, grace/stale/sustained timings,
  publish rates, retry policy); `embodied_motion/config` resource link.
- **Validation and demonstrations:** frozen development-seed manifests and hash
  verification, resumable bounded-batch IK/planning/timing/execution/safety/
  resource/carried-transport validation runner
  (`scripts/validation/motion_planning_validation.py`), controlled grasp/
  transport fixture helper, and `scripts/generate_motion_demos.py` with public
  media `collision_aware_motion.gif`, `motion_planner_comparison.png`,
  `trajectory_tracking.png`, `carried_object_clearance.gif`, and
  `safety_monitor_estop.gif`.
- **Tests and boundaries:** new unit/integration/architecture tests for
  kinematics, IK, scene isolation/collision/allowed contacts/carried objects,
  planners/timing/validator, safety monitor, ROS motion services/execution/
  cancellation/e-stop/reset/monitor injection/render responsiveness/FK-vs-TF,
  and static/runtime privileged-boundary checks; CI fetches pinned assets before
  unit tests and runs non-rendering motion integration tests.

### Validated

- **IK:** 40/40 reachable frozen targets within `0.001 m` / `0.01 rad`; max
  residuals `8.09e-5 m` / `3.68e-5 rad`; latency mean `0.0288 s`, median
  `0.0268 s`, p95 `0.0415 s`, max `0.0538 s`; all six invalid/unreachable/
  timeout/collision probes failed with expected typed reasons.
- **Planning:** Experiment A obstacle-free 50/50 plan and timing success
  (planning latency mean `0.138 s`, max `1.362 s`; timing mean `0.156 s`, max
  `0.491 s`; min sampled clearance `0.01592 m`); Experiment B obstacle 50/50
  plan/timing success (latency mean `0.317 s`, max `0.489 s`; timing mean
  `0.253 s`, max `0.619 s`; min clearance `0.01536 m`); zero limit violations.
- **Direct vs RRT:** direct-interpolation baseline validated on 50 obstacle-free
  cases (`50/50`, latency mean `0.0397 s`, not sabotaged); identical 50 obstacle
  cases: direct `0/50` (all `INVALID_PATH`, latency mean `0.0105 s`), RRT-Connect
  `50/50`, paired `rrt_only_succeeds = 50`.
- **Timing:** 100/100 timed trajectories valid; zero limit violations;
  controller-reference max velocity ≤ `1.240 rad/s`, max acceleration ≤
  `4.961 rad/s²`; conservative time scale mean `2.423`.
- **Genuine ROS execution:** 50/50 obstacle-free and 50/50 obstacle final
  frozen plans executed `SUCCEEDED` through `FollowJointTrajectory`; zero
  failures, unintended contacts, collision events, or safety escalations; max
  final error `0.0156 rad`, max tracking RMSE `0.0238 rad`.
- **Carried-object:** robot-only direct path valid, carried direct path rejected
  (`carried-obstacle_0`), carried RRT-Connect alternative valid (3 waypoints,
  min sampled clearance `0.01044 m`), TOPPRA timed, real physical grasp and
  transport around obstacle `SUCCEEDED` with displacement `0.2273 m`, relative
  displacement change `0.00277 m`, zero unintended contacts, `NOMINAL` safety.
- **Safety/cancellation:** all required outcomes observed (`CANCELLED`,
  `STALE_START`, `SCENE_CHANGED`, `ESTOPPED`, `RESET`, typed `TIMEOUT`, latched
  rejection, explicit reset, independent monitor injection → actual simulator
  e-stop, stale stream e-stop, concurrent planning/rendering cancellation).
  Final measured end-to-end cancellation `0.047 s`, e-stop `0.033 s`, monitor
  injection-to-`ESTOP` `0.099 s` with 1/1 request/response and 0 nominal false
  positives, stale stream `0.697 s`, render-concurrent cancellation `0.066 s`;
  all within 0.5 s budget.
- **Resources:** scene construction mean `0.093 s` (median `0.049 s`), updates
  mean `0.079 s` (median `0.050 s`); 30 repeated OMPL plans 30/30 with RSS delta
  `0.0156 MiB`; peak process RSS `536.6 MiB`; CPU thermal telemetry unavailable
  in WSL2 (NOT MEASURED).
- **Regressions and tests:** Ruff clean; 188 unit, 18 architecture, 12
  non-render sim, 8 render, 17 total sim, 13 non-render integration, 16 total
  integration, 221 full root pytest; 10-package colcon build; colcon test 22
  passed; representative cube/cylinder physical-lift fixtures rerun after
  controller compatibility change both succeeded (lifts `0.1503 m` / `0.1475 m`).

### Known limitations

- Motion validation uses explicit controlled obstacle/carry fixtures and frozen
  development seeds, not perception-derived scenes or full-system benchmarks.
  Perception, scene graph, grasp selection, LLM planner, executive, and full
  benchmark runner remain planned; all full-system benchmark results remain
  **NOT RUN**.
- Collision checking is discretized (~0.02 rad path resolution; ~0.015 rad
  OMPL internal validity) and resolution-dependent, not a continuous-collision
  proof; configured margins are not a universal guarantee for tracking error or
  future perception uncertainty.
- Carried transport uses a controlled physical grasp fixture and explicit
  estimated geometry; the isolated attachment is only in the planning model.
  OMPL is probabilistic with bounded timeout; typed failures are not proofs of
  infeasibility.
- Monitor e-stop validation uses synthetic ROS joint-state injection in an
  isolated fixture; simulation safety is not hardware-certified. CPU thermal
  telemetry is unavailable on the audited host; bounded batches/cooldowns were
  used and GPU telemetry was not treated as CPU temperature.
- OMPL 2.0.3 may emit nanobind shutdown leak diagnostics with exit code 0;
  repeated-planning lifecycle remained stable. Rendering-on-demand CPU limits
  and GPU/CUDA non-validation limitations from the simulation integration
  remain.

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
