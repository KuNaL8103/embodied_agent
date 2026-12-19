# Technical Roadmap — embodied_agent

This roadmap describes the project's validated capabilities and planned
technical features. Planned capabilities are not yet implemented; validated
motion-planning studies use controlled explicit fixtures or explicitly labeled
recorded-observation scene graphs, and live scene validation exercises
development-seed perception-to-motion flows; none are full-system benchmark
results.

## Status overview

| Capability area | Status |
| --- | --- |
| Environment, workspace scaffolding, interfaces, and dependency validation | **Validated** |
| Configurable tabletop simulation and ROS 2 integration | **Validated** |
| RGB-D calibration, TF2 hierarchy, trajectory and gripper controllers, contact safety, evaluation boundary utilities | **Validated** |
| Kinematics, collision-aware motion planning, and extended safety monitoring | **Validated** |
| Event-driven open-vocabulary perception | **Validated** |
| RGB-D 3D scene understanding and spatial reasoning | **Validated** |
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
  with stop-response latencies within the 0.5 s budget (the 0.697 s stale-stream
  escalation includes the 0.5 s stale threshold plus 0.15 s sustained policy
  and evaluation/e-stop round-trip); resource/lifecycle measurements; and seven genuine
  feature-based demonstrations (FK/IK reach, Cartesian approach/retreat,
  planner comparison, collision-aware execution/tracking, carried transport,
  independent-monitor e-stop). Motion studies are component validation, not
  full-system benchmark results; all full-system benchmark results remain
  **NOT RUN**.

### Event-driven open-vocabulary perception

- `embodied_perception` implements an event-driven perception pipeline with
  pinned local Grounding DINO Tiny and SAM 2.1 Hiera Tiny models in a dedicated
  spawned worker process, `/perception/detect` (`INVENTORY`/`TARGETED`), an
  on-demand `/perception/debug_image` topic, synchronized RGB-D observation
  buffering with exact stamp/reset-generation selection, freshness and stale/
  reset invalidation, single-request concurrency control, cooperative
  cancellation with bounded worker termination/restart, per-request timeout
  result discard, structured startup/crash failures, and worker lifecycle
  recovery.
- Query normalization/canonicalization and curated inventory prompt groups;
  category thresholds/aspect/area filters; synonym-aware duplicate suppression
  with nested container/object preservation; deterministic mask color
  classification; explicitly labeled classical HSV marked-region backend;
  row-major background-first RLE instance masks; deterministic ambiguity
  metadata; schema-validated outputs with stage timings and model revisions.
- CPU-only profile validated; GPU profiles defined but unverified and rejected
  at runtime. Models load only from pinned local snapshots; no training,
  fine-tuning, or cloud dependency. The SAM 2.1 model-type warning is observed
  and recorded while valid single-image masks are produced.
- Evaluator-only instance masks and visibility metadata are rendered from the
  exact cached camera snapshot in `eval_mode=true` only; autonomous perception
  packages remain statically isolated from privileged/evaluator interfaces.
  `embodied_eval.perception_metrics` provides independent matching and metrics.
- `perception.launch.py`, frozen calibration/final manifests and config hash,
  resumable bounded-batch ROS and ROS-free validation runners, targeted-query
  validation, concurrent motion/cancel/e-stop/monitor/stale/timeout/reset
  safety validation, equivalence check, and genuine public media.
- Component validation (frozen development seeds, independent evaluator masks):
  40/40 final ROS scenes completed `SUCCESS`; core recall block family 98.6%,
  cube 100%, rectangular block 94.4%, cylinder 88.6%, container 97.5%;
  precision 54.3%, recall 84.1%; matched mask IoU mean 0.970; color conditional
  accuracy 97.3%; 0 final duplicates; 6/6 predefined targeted requests
  completed with honest misses/ambiguity; all concurrent safety checks passed.
  These are perception component validations, not full-system benchmark
  results; all benchmark results remain **NOT RUN**.

### RGB-D 3D scene understanding and spatial reasoning

- `embodied_scene` implements a calibrated RGB-D pipeline: direct NumPy
  back-projection, mask-eroded instance point clouds with depth-discontinuity/
  outlier/voxel/clustering filtering, deterministic RANSAC table-support planes
  with static-prior consistency checks, single-view object geometry (boxes,
  containers/trays/cups with hollow-interior modeling, cylinders, spheres,
  capsules, irregular objects), explicit uncertainty/quality/partial
  observations, cross-label semantic consistency and nested container
  preservation, and robot-excluded depth-residual discovery of unlabeled
  `unknown_obstacle` OBBs with conservative padding.
- Persistent multi-object tracking uses Hungarian association, monotonic IDs,
  occlusion/confirmed/lost/stale lifecycle, duplicate merging, reset-generation
  invalidation without reuse, and explicit non-claims for visually identical
  exchanges. Deterministic robot-base (D9) spatial reasoning emits axis/near/
  containment/support/size/obstruction relations with evidence JSON,
  confidence, and asserted/uncertain/unknown status.
- `scene_node` exposes `/scene/update`, `/scene/graph`, `/scene/get_graph`,
  `/scene/markers`, and `/scene/diagnostics` with exact-observation perception
  requests, timestamp-correct TF/joint context, single-active update,
  cancellation/timeout, reset invalidation, `CURRENT`/`STABLE_AGED` planning
  freshness, and no privileged interfaces in `eval_mode=false`. Scene graphs
  convert to motion collision payloads (including container decomposition and
  unknown-obstacle OBBs); offline artifact-replay payloads are rejected as
  authoritative live planning input.
- Frozen calibration/final manifests and configuration hashes, resumable
  offline recorded-observation and live ROS scene-to-motion validation runners
  with preserved attempts, independent evaluator geometry/spatial/unknown-
  obstacle metrics, deterministic synthetic and genuine live tracking checks,
  offline perception-derived planning study, tests/boundary checks, public
  demonstrations, and documentation.

Component validation (frozen development seeds, independent evaluator ground
truth, CPU-only): calibration 3/3 scenes and 8/8 GT matched with median XY
4.00 mm; final 40-scene offline reconstruction 40/40 success, 219/238 visible
physical GT matched (92.0%; visible 94.8%, partial 69.2%), median XY **4.04 mm**
(≤10 mm target), mean 3.51 mm, p95 6.48 mm (three >20 mm outliers investigated),
height error median 0.030 mm, dimension error median 4.69/6.00 mm, footprint
IoU mean 0.796, support accuracy 100%; 87 yaw-observable median error 1.25e-6
rad; spatial conditional accuracy 97.23% with 0 contradictions; unknown
obstacles 20 nodes/0 false unknown, 19/19 unmatched visible GT covered, 10/10
obstacle-category GT collision-covered; offline pipeline mean 0.887 s. Live
ROS validation on 20 fresh development scenes with real pinned models and
`eval_mode=false` completed 20/20 perception → scene → planning → execution
flows with **zero unintended contacts**, `NOMINAL` safety, 20/20 stale/obsolete
plan `SCENE_CHANGED` rejections, and runtime no privileged interfaces; scene
update mean 94.24 s dominated by CPU model inference, downstream pipeline mean
5.32 s, planning mean 5.12 s, execution mean 0.788 s, process-tree peak RSS
4103.95 MiB. Synthetic tracking 10/10 scenarios and genuine live 3-update
sequence passed (ID stability 1.0, 0 duplicate tracks). Offline
perception-derived direct-vs-RRT planning study verified semantic/container and
unknown-obstacle collision effects. Five genuine public figures (63–315 KB)
and tests/build evidence were added; all full-system benchmark results remain
**NOT RUN**.

## Planned capabilities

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
