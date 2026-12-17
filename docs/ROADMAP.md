# Technical Roadmap — embodied_agent

This roadmap describes the project's validated capabilities and planned
technical features. Planned capabilities are not yet implemented; validated
motion-planning studies use controlled explicit fixtures and are not
perception-driven or full-system benchmark results.

## Status overview

| Capability area | Status |
| --- | --- |
| Environment, workspace scaffolding, interfaces, and dependency validation | **Validated** |
| Configurable tabletop simulation and ROS 2 integration | **Validated** |
| RGB-D calibration, TF2 hierarchy, trajectory and gripper controllers, contact safety, evaluation boundary utilities | **Validated** |
| Kinematics, collision-aware motion planning, and extended safety monitoring | **Validated** |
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

### Kinematics, collision-aware motion planning, and safety supervision

- `embodied_motion` implements isolated Panda forward kinematics and 6×7
  world-frame TCP Jacobians verified against finite differences; deterministic
  multi-restart Mink IK (`FrameTask` on the actual hand frame transformed to
  `panda_hand_tcp`, configuration/velocity/posture/self-collision limits, DAQP,
  independent FK verification, candidate ranking/filtering, typed failures);
  straight-line collision-aware Cartesian approach/retreat with sequential IK;
  and an independent `PlanningScene` owning its own MuJoCo `MjModel`/`MjData`
  built only from the pinned Panda, static table geometry, and explicit typed
  collision objects with provenance/padding/uncertainty/versioning and isolated
  carried-object attachment.
- Collision checking via MuJoCo distance queries covers robot self-collision
  (adjacent-link exclusions only), robot-table/obstacle, gripper-obstacle,
  carried-object-environment and carried-vs-unintended-robot checks, configurable
  clearances, intermediate-state path validation (~0.02 rad resolution),
  narrow allowed-contact contexts (no leakage), and carried attach/detach
  duplicate prevention. Discretized checks are documented as resolution-dependent.
- Genuine official OMPL 2.0.3 `RRTConnect` in 7-D joint space with conservative
  internal validity resolution, goal/pose resolution through multiple IK
  candidates, shared deadlines, deterministic shortcutting with revalidation,
  lifecycle cleanup, and typed failures; direct-interpolation baseline uses
  identical scene/margins/policies/resolution and rejects intermediate collisions.
- TOPPRA 0.6.11 `ParametrizeConstAccel` time parameterization with spline
  resampling/retry, collision revalidation, dense limit validation, conservative
  time scaling for discretized and controller-interpolated limits; controller
  compatibility via optional point velocities/accelerations with cubic Hermite
  interpolation (zero-velocity points preserve historical smoothstep); explicit
  trajectory validator; reusable `FollowJointTrajectory` executor with
  stale-start/scene/reset checks, tracking monitors, cancellation, e-stop/reset
  handling, and structured outcomes/metrics.
- Independent `safety_monitor_node` process observing `/joint_states`, `/clock`,
  `/safety/status`, and `/diagnostics`; joint/velocity/workspace/fault/stale-state
  checks with grace, sustained-violation, warnings, latching, retry policy,
  separate status/diagnostics, and calls to authoritative
  `/safety/trigger_estop`; explicit reset required; never writes actuators.
- ROS services `/motion/solve_ik`, `/motion/plan_joint_path`,
  `/motion/update_planning_scene` with bounded concurrency and atomic scene
  updates; `motion.launch.py` launches simulation, monitor, and services with
  `eval_mode=false` default; static/runtime privileged-boundary checks extended
  to `embodied_motion`.
- Quantitative component validation (frozen development seeds and thresholds;
  preserved attempts): 40/40 IK reachable successes; 50/50 obstacle-free and
  50/50 obstacle RRT-Connect plans timed; 0/50 direct vs 50/50 RRT paired
  comparison on the same obstacle cases; 50/50 + 50/50 genuine ROS executions
  with zero unintended contacts/collision events/safety escalations; carried
  robot-only valid/direct-carried collision/RRT alternative and real physical
  transport success; 100/100 timing/controller-reference validations with zero
  limit violations; safety/cancellation/stale/reset/monitor-injection outcomes
  within the 0.5 s budget; resource/lifecycle measurements; and seven genuine
  feature-based demonstrations (FK/IK reach, Cartesian approach/retreat,
  planner comparison, collision-aware execution/tracking, carried transport,
  independent-monitor e-stop). Motion studies are component validation, not
  full-system benchmark results; all full-system benchmark results remain
  **NOT RUN**.

## Planned capabilities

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
