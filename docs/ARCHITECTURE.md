# Architecture — embodied_agent

This document defines the architecture baseline, its non-negotiable constraints,
the implemented simulation/ROS 2 integration, and the planned end-to-end
pipeline. The broader autonomous stack (perception workers, scene graph,
motion planning services, manipulation skills, local LLM planning, behavior-tree
executive, full benchmark runner) is planned and not yet implemented.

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
    PL --> SIM[sim_node: MuJoCo Franka Panda tabletop simulation\nROS 2 Jazzy]
    SIM --> BT
    SIM -. privileged only in eval_mode .-> EVAL[Independent evaluator]
```

Target operating system: Ubuntu 24.04 LTS, Python 3.12, ROS 2 Jazzy.
Primary validated profile: **CPU-only**. GPU acceleration is optional and must
be explicitly enabled by a resource profile.

## 2. End-to-end pipeline (planned)

The planned autonomy pipeline remains:

```text
Natural-language instruction
  -> object-query extraction
  -> event-driven RGB-D observation
  -> Grounding DINO Tiny detection
  -> SAM 2.1 Hiera Tiny segmentation
  -> Open3D metric reconstruction
  -> localization and tracking
  -> structured spatial scene graph
  -> local LLM symbolic planning
  -> deterministic validation
  -> behavior-tree execution
  -> geometric grasp synthesis
  -> Mink IK
  -> OMPL collision-aware planning
  -> TOPPRA trajectory timing
  -> feedback trajectory execution (sim_node action servers — implemented)
  -> outcome verification and recovery
```

The LLM never emits executable code, shell commands, raw actuator commands, or
joint trajectories. It may only produce JSON conforming to a schema that
references supported catalog skills and semantics; deterministic validation and
simulation/control safety checks remain authoritative.

## 3. Implemented simulation and ROS 2 computation graph

`sim_node` is implemented in `embodied_sim` and is the single live actuator
owner (D1):

```mermaid
flowchart TB
    SIM[sim_node\nsingle live actuator owner] -->|/clock| ALL[use_sim_time consumers]
    SIM -->|/joint_states| ALL
    SIM -->|/tf, /tf_static| ALL
    SIM -->|/camera/color/*, /camera/depth/*| PER[planned perception]
    SIM -->|/diagnostics| MON[monitoring]
    SIM -->|/safety/status| ALL
    CLI[ROS action/service clients] -->|FollowJointTrajectory, GripperCommand, reset, estop| SIM
    EVAL[planned eval_node\neval_mode only] -.->|/sim_eval/get_ground_truth| SIM
```

Node implementation status:

| Node | Current status |
| --- | --- |
| `sim_node` | **Implemented and verified** (`embodied_sim`) |
| `env_probe` (diagnostic) | **Implemented and verified** (`embodied_bringup`); environment diagnostic only |
| `safety_monitor_node` | Planned (`embodied_motion` scaffold) |
| `perception_node` | Planned (`embodied_perception` scaffold) |
| `scene_node` | Planned (`embodied_scene` scaffold) |
| `motion_service_node` | Planned (`embodied_motion` scaffold) |
| `skill_server_node` | Planned (`embodied_skills` scaffold) |
| `task_planner_node` | Planned (`embodied_task_planning` scaffold) |
| `executive_node` | Planned (`embodied_executive` scaffold) |
| `eval_node` | Planned; `embodied_eval` trace/hashing/client utilities implemented |

### `embodied_sim` core structure

| Module | Responsibility |
| --- | --- |
| `configuration.py` | Loads/validates `config/robot.yaml`, `simulation.yaml`, `cameras.yaml`, `objects.yaml`, and scenario YAML files; resolves source or installed configuration; computes configuration hashes |
| `robot_model.py` | Verifies Menagerie joint/body/actuator name-to-index mappings, limits, home keyframe, TCP offset |
| `transforms.py` | Quaternion (MuJoCo `wxyz` ↔ ROS `xyzw`), camera look-at, camera body/optical frame conversions, relative transforms |
| `object_library.py` | Procedural category dimension sampling, footprints, heights, geometry summaries |
| `scenario_generator.py` | Deterministic NumPy PCG64 placement, workspace/reachability constraints, bounded rejection sampling, canonical scenario hashing |
| `model_builder.py` | Composes scene XML including the unmodified pinned Menagerie Panda, table, objects, containers, trays, visual regions, lights, camera |
| `camera.py` | Pinhole intrinsics (`fx=fy=0.5*H/tan(fovy/2)`, `cx=(W-1)/2`, `cy=(H-1)/2`), projection/back-projection, MuJoCo-to-optical transforms, depth cleanup/clipping/noise/dropout |
| `rendering.py` | Synchronous `CameraRenderer` with mirror `MjData`; `RenderingWorker` dedicated thread with latest-frame-only bounded queue and generation dropping |
| `trajectory_controller.py` | Joint-name mapping, trajectory validation/interpolation, feedback-based arm controller, tolerance/path/goal checks, outcomes |
| `gripper_controller.py` | Jaw-width convention mapping, actuator command translation, force-limited command handling, reached/stall/timeout states |
| `contact_monitor.py` | Contact pair classification into robot self/table/static/object, gripper-object, object-support, object-object |
| `safety.py` | Thread-safe safety state, latch, fault replacement, explicit reset requiring a safe condition |
| `sim_world.py` | Owns live `MjModel`/`MjData`, scenario state/reset, controllers, single `_write_actuators` writer, TF snapshot, diagnostics, privileged snapshot API |
| `sim_node.py` | ROS 2 wrapper: topics, TF broadcasters, QoS, diagnostics, action servers, services, eval-mode-gated ground-truth service, physics thread, rendering worker lifecycle, clean shutdown |
| `privileged/ground_truth.py` | Isolated evaluator ground-truth provider |
| `state_snapshot.py` | Robot state snapshot dataclass and canonical physical-state hashing |

### Physics ownership and timing (D1, D2, D11)

- **Single writer:** `SimWorld._write_actuators` is the only location in runtime
  source that writes live `data.ctrl`. Controllers return desired actuator
  commands; rendering, ROS callbacks, diagnostics, and services never write
  controls.
- **Fixed simulation-time control tick:** 0.01 s control period (5 physics
  substeps of 0.002 s) with feedback PI outer correction around the Menagerie
  position servos. Wall-clock pacing supports configurable real-time factor
  (`rtf`); simulation-time and wall-clock rates are reported separately.
- **Thread separation:** in `sim_node`, a dedicated physics/control thread steps
  physics and publishes state; a separate rendering worker thread owns its own
  MuJoCo mirror `MjData` and EGL/OpenGL renderer context. Action callbacks run
  in a reentrant callback group under a multi-threaded executor; services and
  callbacks never mutate live simulation state outside `SimWorld`'s lock.
- **Rendering isolation:** rendering consumes immutable snapshots
  (`qpos`, `qvel`, time, generation, sequence); the worker queue holds at most
  one pending latest snapshot, increments dropped-superseded counters, and drops
  results from stale reset generations. Physics, safety, cancellation, and
  e-stop paths do not wait on rendering.
- **Reset:** scenario reset cancels active goals (recording reset cancellations),
  rebuilds/restores robot and object initial states, resets controller
  internal state and hold targets, clears stale contact faults while preserving any
  latched e-stop, increments `reset_generation`, and keeps node simulation time
  globally monotonic. Standalone `SimWorld` can perform deterministic resets
  that restart simulation time at zero. Frames and commands from earlier
  generations are rejected/dropped.
- **Physics timestep:** 0.002 s (verified value retained).

### Controllers and safety

- **Arm action (`/arm_controller/follow_joint_trajectory`):** expects canonical
  ROS joint names `panda_joint1`–`panda_joint7` in any order (all seven required,
  no duplicates/unknown names). Under the supported zero-velocity smoothstep
  interpolation policy it validates finite positions/dimensions/timestamps,
  position limits, velocity/acceleration limits, header timestamp age, start
  state tolerance, and maximum duration. Feedback carries desired/actual/error
  positions and velocities. Success requires measured final error within goal
  tolerance (or settling within goal-time tolerance); path tolerance violations
  abort execution. Concurrent arm goals are rejected deterministically. Cancel
  enters a measured-position hold; e-stop latches and aborts the active goal.
- **Gripper action (`/gripper_controller/gripper_cmd`):** public position is
  total finger displacement `finger_joint1 + finger_joint2` in `[0, 0.08] m`;
  inner pad gap equals width + 0.003 m. Commands map linearly to the Menagerie
  tendon actuator range `[0, 255]`. `max_effort > 0` caps the commanded tendon
  force using the actuator's implemented force law; `max_effort = 0` uses the
  full configured actuator command; negative, non-finite, out-of-range, or
  above-actuator-limit requests are rejected. Results distinguish reached
  target, contact stall, timeout, cancellation, and e-stop. A stalled gripper is
  not treated as proof of successful object retention.
- **Hold/stop policy:** on e-stop or cancellation the arm commands a hold at its
  measured joint configuration; the gripper freezes its last command so a held
  object is not intentionally dropped. This matches the simulated position-servo
  actuators. New goals are rejected while the safety state is not `NOMINAL`;
  e-stop requires explicit `/safety/reset` while goals are inactive, motion is
  stopped, and no contact faults are active. This simulated safety mechanism is
  not hardware-certified.
- **Contact policy:** robot self-contact, robot–table/static, and non-finger
  robot–object contacts above the force threshold downgrade safety to
  `DEGRADED`; intentional gripper–object contact is allowed. Contact faults are
  reported with generic categories and forces, never object identities.

### Privileged evaluation boundary (D7)

- `embodied_sim.privileged.GroundTruthProvider` is isolated under
  `embodied_sim/privileged/`.
- `/sim_eval/get_ground_truth` is created **only** when `sim_node` starts with
  `eval_mode:=true` (default false); `ResetScenario` rejects attempts to change
  `eval_mode` at runtime.
- Ordinary ROS topics, TF frames, diagnostics, and safety messages contain no
  privileged object poses or identities. TF never publishes movable-object
  frames.
- Static AST checks reject privileged imports/references in autonomous packages
  and verify that the privileged import in `sim_node` is inside the
  `if self.eval_mode:` branch. Runtime ROS integration tests verify service
  presence/absence, evaluator client access, and absence of privileged data on
  ordinary interfaces. This is an architectural data-access boundary, not a
  complete security sandbox.
- The isolated contact-physics validation fixture under `scripts/validation/`
  uses privileged ground-truth poses and test-only numerical IK; runtime
  packages do not import it.

## 4. Package boundaries and responsibilities

| Package | Build type | Responsibility | Current status |
| --- | --- | --- | --- |
| `embodied_interfaces` | `ament_cmake` + `rosidl` | Custom messages/services/actions (v0 provisional) | **Implemented & compiled** |
| `embodied_sim` | `ament_python` | MuJoCo world, scenario generation, robot model, camera/TF, controllers, safety/contact monitoring, ROS 2 `sim_node`, privileged provider | **Implemented & verified** |
| `embodied_motion` | `ament_python` | Kinematics, Mink IK, isolated planning scene, collision checks, motion planning, trajectory timing, extended safety monitor | Scaffold |
| `embodied_perception` | `ament_python` | Grounding DINO/SAM 2.1 integration, inference workers, image processing, detection/segmentation outputs | Scaffold |
| `embodied_scene` | `ament_python` | RGB-D reconstruction, 3D localization, tracking, geometric estimation, spatial relations, structured scene graphs | Scaffold |
| `embodied_skills` | `ament_python` | Geometric grasp synthesis and reusable manipulation skills | Scaffold |
| `embodied_task_planning` | `ament_python` | Local LLM client, structured schemas, referring-expression handling, deterministic validation, plan repair | Scaffold |
| `embodied_executive` | `ament_python` | Behavior-tree execution, task supervision, recovery, cancellation, outcome verification | Scaffold |
| `embodied_bringup` | `ament_python` | Launch files, RViz config, system configuration, environment probe | **Launch/RViz + verified `env_probe`** |
| `embodied_eval` | `ament_python` | Independent evaluation utilities: hashing, versioned trace recording, evaluator-side ground-truth client, future metrics/runner | **Utilities implemented** |

## 5. Architectural decisions

### D1 — Single actuator owner

- **Decision:** `sim_node` (and its `SimWorld` core) exclusively owns MuJoCo
  physics, stepping, rendering, joint trajectory execution, gripper control, and
  contact monitoring. Only its `_write_actuators` method writes live actuator
  commands.
- **Status:** Implemented; verified by static checks and runtime action tests.
- **Limitation:** Static checks cover source-level ownership; runtime evidence
  shows action-driven motion through one node, but does not constitute a
  kernel-enforced sandbox.

### D2 — Simulation time

- **Decision:** ROS consumers use `use_sim_time=true`; `sim_node` publishes
  `/clock` at 100 Hz simulation time (0.01 s control ticks) with consistent
  timestamps for joint states, TF, and RGB-D observations. Wall-clock latency is
  measured separately. Arm holds its position when idle.
- **Status:** Implemented for `sim_node`; node simulation time remains monotonic
  across scenario resets, with reset generations preventing stale observations.
  Reset-epoch handling is implemented and tested. Startup/shutdown/safety
  deadlines use wall-clock mechanisms.
- **Limitation:** `sim_node` itself paces physics from wall-clock time and
  publishes simulation time; downstream nodes must enable `use_sim_time`.

### D3 — Event-driven perception

- **Decision:** Foundation-model inference does not run continuously at camera
  frame rate. Perception runs at task start, after relevant manipulation
  actions, when observations are stale, after relevant execution failures, and
  when verification/recovery requires fresh observations.
- **Status:** Configuration and topic contract implemented; perception workers
  planned.

### D4 — Independent planning state

- **Decision:** Collision-aware motion planning operates on an isolated MuJoCo
  planning model constructed from known static geometry, estimated object
  geometry/poses, perception-derived object poses, and legitimate robot state.
  Planning never mutates live simulation. Carried-object attachment may occur
  only in the isolated planning model for collision checking.
- **Status:** Planned for the motion-planning/scene integration; live simulation
  has no object-robot weld or attachment constraints.

### D5 — Reusable manipulation skills

- **Decision:** Manipulation skills are reusable, parameterized, ROS-independent
  core algorithms behind a thin ROS action interface (`/skills/execute`).
  Catalog: reach, grasp, pick, place, push, stack, release, retreat.
- **Status:** Planned; `sim_node` action servers provide the low-level execution
  interface skills will use.

### D6 — Deterministic ambiguity handling

- **Decision:** Detect ambiguous referring expressions deterministically and
  request clarification or safely reject; do not trust the LLM alone.
- **Status:** Planned for the local LLM planning integration.

### D7 — Privileged-state isolation

- **Decision:** Three tiers: autonomous components use camera-derived
  observations, estimated geometry, and legitimate robot proprioception;
  simulation/low-level control may access physics state for control and safety;
  independent evaluator may access privileged object state only in explicit
  `eval_mode`.
- **Status:** Implemented for the simulation/evaluator boundary with static AST
  checks and runtime ROS audits. `GetGroundTruth` server exists only in eval
  mode. The controlled physics-validation fixture is isolated and uses
  privileged state/test-only IK by design.
- **Limitation:** Architectural boundary, not a complete security sandbox.

### D8 — Reactive behavior-tree execution

- **Decision:** The executive uses behavior trees (`py_trees`; thin custom ROS
  bridge unless `py_trees_ros` is installed and verified) supporting reactive
  conditions, cancellation, bounded retries, re-perception, alternative grasps,
  replanning, and safe termination.
- **Status:** Planned; `py_trees` compatibility verified in the foundation.

### D9 — Spatial reference convention

- **Decision:** Robot-base frame `panda_link0`: `+x` forward/away from robot,
  `+y` left, `+z` up; left/right = ±y; "in front of" = closer to the robot;
  "behind" = farther. Stored in `config/robot.yaml`.
- **Status:** Convention validated by config tests; camera/robot frames are
  published consistently in TF.

### D10 — RGB-D convention

- **Decision:** Depth `32FC1` in meters, aligned with RGB; document intrinsics,
  optical frame, extrinsics, depth semantics, invalid depth, optional
  noise/dropout. Prefer direct `sensor_msgs/Image` ↔ NumPy conversion.
- **Status:** Implemented and calibrated. MuJoCo depth is already metric z-depth
  along the camera viewing axis (no second nonlinear conversion). Invalid,
  non-positive, and out-of-range/background pixels are 0.0; noise/dropout default
  to disabled. Camera intrinsics use `fx=fy=0.5*H/tan(fovy/2)`,
  `cx=(W-1)/2`, `cy=(H-1)/2` for pixel-center convention. Optical frame is
  `camera_color_optical_frame` (`z` forward, `x` right, `y` down).
- **Limitation:** Software EGL rendering on the CPU-only host limits sustained
  rates to roughly 1–2 Hz depending on resolution.

### D11 — Inference isolation

- **Decision:** Foundation-model/LLM inference must not block physics, control,
  safety monitoring, e-stop, or cancellation. Use isolated workers/callback
  groups and resource profiles.
- **Status:** `sim_node` isolates physics and rendering threads; action/service
  callbacks are reentrant and bounded. Perception/LLM workers are planned.
  Software rendering in the dedicated worker can increase CPU usage and
  occasional control jitter (measured mean <0.5 ms, max <5 ms at 1–2 Hz), while
  safety response remained ~13–20 ms in measured tests.

### D12 — Minimal dependency architecture

- **Decision:** Prefer direct MuJoCo, Mink, OMPL integration; no MoveIt 2,
  `ros2_control`, or redundant middleware unless justified. TOPPRA selected as
  the single trajectory timing dependency.
- **Status:** Maintained; no MoveIt 2 or `ros2_control` added. ROS dependencies
  are standard Jazzy packages (`control_msgs`, `sensor_msgs`, `tf2_ros`,
  `diagnostic_msgs`, `rosgraph_msgs`, `geometry_msgs`, `std_msgs`,
  `builtin_interfaces`).

## 6. Verified compatibility findings and limitations

1. **Menagerie naming mapping:** bodies `link0`..`link7`, `hand`, `left_finger`,
   `right_finger` map to ROS frames `panda_link0`..`panda_link7`, `panda_hand`,
   `panda_leftfinger`, `panda_rightfinger`; joints `joint1`..`joint7`,
   `finger_joint1/2` map to `panda_joint1`..`panda_joint7`,
   `panda_finger_joint1/2`; actuators `actuator1`..`actuator7` drive the arm and
   `actuator8` drives the coupled `split` tendon. The pinned source assets are
   unmodified.
2. **TCP:** `panda_hand_tcp` is static relative to `panda_hand` at
   `(0, 0, 0.1034) m`, aligned with fingertip pad geometry.
3. **Gripper mechanics:** the Menagerie tendon actuator behaves as a
   force-limited position servo (range 0–255 corresponding to 0–0.04 m tendon
   length / 0–0.08 m total finger displacement). Jaw closing force at a 5 cm
   grasp is approximately 2.5 N in the model; contact physics validation uses
   light (≈0.06 kg) objects with physically reasonable density and friction 0.8.
4. **Palm clearance:** grasping tall cylinders at their vertical center can
   collide the palm with the object top; the validation fixture positions the
   TCP 0.025 m below the object top so the palm clears both cubes and 8 cm
   cylinders.
5. **Depth semantics and pixel center:** MuJoCo `Renderer` depth is metric
   z-depth along the camera axis; projection uses pixel-center convention
   `cx=(W-1)/2`, `cy=(H-1)/2`. Measured noise-free back-projection error on the
   calibration board is 1.504 mm (≤ 2 mm target), dominated by pixel
   quantization; rendered depth error is below 0.001 mm.
6. **Rendering backend:** `MUJOCO_GL=egl` works headlessly with Mesa `llvmpipe`
   software rasterization in WSL2; `libOSMesa` is absent. Measured 640×480 mean
   rendering latency is ~152 ms RGB + ~17 ms depth (~171 ms combined). The
   dedicated worker holds its own mirror `MjData`, renderer context, and
   latest-frame-only queue; default camera rate is 1 Hz, with 2 Hz verified at
   320×240.
7. **Interactive viewer:** the WSLg GLFW viewer probe timed out historically;
   `sim.launch.py` accepts `viewer`/`headless` arguments and logs a warning
   while continuing headless. Headless RGB-D rendering and recording are
   fully operational. RViz is optional, showing TF and camera images without
   robot meshes (no dedicated `franka_description` package installed).
8. **ROS Python / venv bridge:** `scripts/env.sh` exposes only the project venv
   site-packages via `PYTHONPATH`, sets `PYTHONNOUSERSITE=1`, and keeps apt
   NumPy 1.26.4. `colcon`-generated scripts with `#!/usr/bin/python3` import
   venv dependencies correctly. `sim_node` is launched via `ros2 launch` after
   `source scripts/env.sh`; package share directories include configuration and
   launch resources.
9. **ROS Python message detail:** `diagnostic_msgs/DiagnosticStatus.level` is an
   octet represented as a `bytes` object in Python; the node sets `bytes([level])`.
10. **Shutdown behavior:** `sim_node` installs wall-clock SIGINT/SIGTERM handlers
    after `rclpy.init`, cancels active goals, stops physics/rendering threads
    while the ROS context is valid, and then destroys the node/context so clean
    shutdown exits with code 0 and no invalid-context publish errors.
11. **Local LLM / perception foundation:** Ollama 0.40.22 + `qwen3:1.7b` and
    pinned Grounding DINO Tiny / SAM 2.1 Hiera Tiny CPU inference were validated
    in the foundation; final model choice and runtime integration remain
    planned. `py_trees_ros` requires admin apt install.
12. **No MoveIt 2 / ros2_control:** deliberately excluded per D12.

## 7. Safety architecture (current and planned)

- **Implemented:** `sim_node` contact monitoring, `DEGRADED`/`ESTOP` state
  machine, latched e-stop with hold policy, explicit reset gating, goal
  cancellation, bounded queues, controller path/goal tolerance monitoring,
  diagnostics, and wall-clock timing of e-stop/cancellation response.
- **Planned:** extended independent `safety_monitor_node` in `embodied_motion`
  with broader limits/faults and integration with planning/skill layers.
- **Measured:** e-stop service-to-aborted-goal latency 12.7–14.0 ms with camera
  active, ~12.8 ms with camera off; cancellation 19.4–20.2 ms with camera
  active, ~15.1 ms with camera off. Budget: ≤0.5 s at rtf ≥ 1 (design target
  0.25 s); measured values are far below budget. This is simulation safety, not
  hardware-certified safety.

## 8. Recovery architecture (planned)

Recovery remains planned for the executive integration: behavior-tree
conditions detect failures, targeted re-perception refreshes scene state,
motion replanning and alternative grasps run within retry budgets, and
high-level replanning can request plan repair; all paths support cancellation
and safe termination. The simulation action servers already support timeout,
cancellation, and e-stop for skill/executive use.

## 9. Verified vs planned summary

| Area | Proposed | Implemented & verified |
| --- | --- | --- |
| ROS packages | 10 packages | 10 buildable packages; `embodied_sim` / `embodied_bringup` / `embodied_eval` functional |
| Simulation | MuJoCo Franka Panda tabletop | `sim_node` live physics, scenarios, objects, reset epochs, deterministic hashes, TF, RGB-D, actions/services |
| Cameras | Calibrated RGB-D | 640×480 calibrated EGL rendering, `rgb8`/`32FC1` ROS topics, ≤1.504 mm back-projection error |
| Control | Joint trajectory + gripper actions | Feedback arm controller, gripper width/stall/effort controller, safety hold/cancel/e-stop |
| Safety | Contact monitoring + estop | Implemented contact classes, degraded faults, latched e-stop, explicit reset |
| Privileged boundary | Eval-only ground truth | Isolated provider + eval_mode-gated ROS service + static/runtime checks |
| Evaluation | Traces/hashes + future runner | Hashing, JSONL trace recorder, evaluator client implemented; full evaluator/benchmark runner planned |
| Kinematics / planning / perception / scene / skills / LLM / executive | Full autonomy | Foundation dependency validation only; functional nodes planned |
| Benchmarks | Profiles/splits/metrics | Defined; all results **NOT RUN** |
| CI | GitHub Actions | CPU CI configured; rendering tests run locally |
