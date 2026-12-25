# Technical Roadmap — embodied_agent

This roadmap describes the v0.1.0 validated capabilities and deferred technical
features. Planned capabilities are not yet implemented; validated
motion-planning studies use controlled explicit fixtures or explicitly labeled
recorded-observation scene graphs, manipulation-skill validation uses a
disclosed controlled physical fixture plus a fresh live perception-driven ROS
pilot, local symbolic-planning validation uses a frozen development-set
component evaluation plus real-model ROS action checks, live scene validation
exercises development-seed perception-to-motion flows, and the behavior-tree
executive is validated by deterministic unit/mock-ROS suites plus bounded
genuine live qualification evidence (exact outcomes documented in
[TESTING.md](TESTING.md)); none are full-system benchmark results.

## Status overview

| Capability area | Status |
| --- | --- |
| Environment, workspace scaffolding, interfaces, and dependency validation | **Validated** |
| Configurable tabletop simulation and ROS 2 integration | **Validated** |
| RGB-D calibration, TF2 hierarchy, trajectory and gripper controllers, contact safety, evaluation boundary utilities | **Validated** |
| Kinematics, collision-aware motion planning, and extended safety monitoring | **Validated** |
| Event-driven open-vocabulary perception | **Validated** |
| RGB-D 3D scene understanding and spatial reasoning | **Validated** |
| Reusable geometric manipulation skills | **Partially validated** (controlled fixture + five-case live pilot + bounded live runtime qualification; full live-family cohort not executed) |
| Local LLM symbolic planning and deterministic validation | **Validated** (frozen development-set component evaluation + real-model ROS action validation) |
| Reactive behavior-tree executive and autonomous recovery | **Implemented and validated** (deterministic unit/mock-ROS suites + bounded genuine live qualification 13/13 current cases: 2 nominal real-model flows and all 11 evaluation-only fault scenarios; full randomized nominal/fault populations deferred to integrated benchmarking) |
| Unified full-system bringup, instruction CLI, benchmark infrastructure and independent system evaluation | **Implemented and verified/audited** (unified launch + readiness probe + CLI + versioned frozen manifests + static protocol validator + resumable bounded runner with committed runtime profile/process/stream audit + independent system evaluator/outcome categories; process-isolated headless rendering verified offline/ROS; eval_mode=false startup audit and one bounded live qualification episode passed; original Smoke 12 executed/aggregated in bounded batches with host-stall-dominated outcomes; corrected Smoke v2 versioned manifests validate with zero findings and preserved one pre-final archived attempt, while final live execution is BLOCKED/PARTIAL after external host stalls and a post-isolation host-resource preflight blocked retry; consolidated/deferred/Standard/Extended/ablations/held-out NOT RUN) |
| Release hardening and final documentation | **Complete for v0.1.0** (hygiene, license/attribution audit, README/docs/CHANGELOG verification, release media curation, tests/build/manifest/CI verification, annotated tag and GitHub Release) |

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
  CI. The Smoke 12 profile was subsequently executed in bounded batches
  (host-stall-dominated; see BENCHMARKS.md); all larger benchmark suites and
  held-out evaluation remain **NOT RUN**.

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
  full-system benchmark results; the Smoke 12 profile was executed in bounded
  batches (host-stall-dominated; see BENCHMARKS.md) and all larger full-system
  benchmark suites remain **NOT RUN**.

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
  results; the Smoke 12 profile was executed in bounded batches (see
  BENCHMARKS.md) and all larger benchmark suites remain **NOT RUN**.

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
and tests/build evidence were added; the Smoke 12 profile was executed in
bounded batches (host-stall-dominated; see BENCHMARKS.md) and all larger
full-system benchmark suites remain **NOT RUN**.

### Autonomous geometric manipulation skills

- `embodied_skills` implements deterministic geometric grasp synthesis and a
  parameterized ROS-independent skill catalog behind `/skills/execute`:
  `reach`, `grasp`, `pick`, `place`, `push`, `stack`, `release`, `retreat`,
  `move_to_perception_pose`, and `move_home`. The catalog is exported
  deterministically to `config/skill_catalog.yaml` from `config/skills.yaml`.
- Skills select only scene-graph object IDs, validate fresh planning-usable
  scenes, synchronize an isolated motion-planning scene, and execute collision-
  aware trajectories and gripper commands through public ROS interfaces. No
  live-scene weld, artificial attachment, teleportation, or privileged-state
  access is used; carried-object attachment exists only in the isolated
  planning model and holding-state bookkeeping.
- Typed outcomes cover `SUCCESS`, `NO_GRASP_FEASIBLE`, `GRASP_NO_CONTACT`,
  `GRASP_SLIP`, `MOTION_PLAN_FAILED`, `UNREACHABLE`, `COLLISION_EVENT`,
  `OBJECT_NOT_FOUND`, `OBJECT_MOVED`, `STALE_SCENE`, `PLACE_UNSTABLE`,
  `TIMEOUT`, `CANCELLED`, `ESTOPPED`, plus structured validation/verification
  codes. Holding states (`EMPTY`, `CANDIDATE`, `PROVISIONALLY_HELD`,
  `VERIFIED_HELD`, `UNCERTAIN`, `RELEASED`, `LOST`), declared/verified effects,
  stage timings, JSONL traces, and single-active-skill busy/cancel/timeout
  handling are exposed through the action result/feedback.
- Scene understanding supports targeted updates with validated queries and
  manipulation relocation hints, freshness/version/reset checks, and
  role-safe tracking so depth-only unknown clusters cannot overwrite perceived
  semantic geometry. `skills.launch.py` launches the complete simulation,
  perception, scene, motion, safety, and skill stack with `eval_mode=false`.
- Validation combines disclosed controlled physical-fixture families
  (pick/place containers, relative placement, two/three-block stacks, marked-
  region pushes, deliberate low-effort slip stress) with a fresh
  perception-driven live ROS pilot using real pinned models, `eval_mode=false`,
  runtime privileged-interface audits, and safety-recovery logging. The
  controlled fixture is explicitly non-autonomous; the live pilot currently
  covers only five cases and the bounded runtime qualification covers one
  nominal pick/place episode plus focused fault tests. Mandatory full-family
  live validation (>=30 container pick/place episodes covering cubes and
  cylinders, >=10 relative placement, >=10 two-block stacks, >=10 three-block
  stacks, >=10 marked-region pushes, and genuine physical slip detection)
  remains outstanding; the frozen 80-episode runner and independent physical
  evaluator are implemented. These are component validation results, not
  full-system benchmark results; the Smoke 12 profile was executed in bounded
  batches (host-stall-dominated; see BENCHMARKS.md) and all larger full-system
  benchmarks remain **NOT RUN**.
- Controlled physical-fixture validation (frozen development seeds, disclosed
  non-autonomous fixture; frozen manifest `dea242e51656fbde23a93a4ff9468b0e6225577d6407869d29c790b838449812`)
  passed every family threshold: 76/80 episodes succeeded (95.0%) with 80/80
  `NOMINAL` safety and zero safety faults — container pick/place 29/30
  (96.7%), relative placement 10/10 (100%), two-block stack 10/10 (100%),
  three-block stack 10/10 (100%), marked-region push 8/10 (80%), low-effort
  slip stress 9/10 (90%); typed failures remain preserved and reported.
- Fresh perception-driven live ROS pilot (real pinned local models,
  `eval_mode=false`, runtime privileged-interface audit; frozen manifest
  `06fbeeca9bd77af8f9280641e45e106b6f8ce2ba4092ed2f6169b013cfc26358`)
  succeeded in **5/5 cases** (cube container pick/place, cylinder marked-region
  pick/place, relative `left_of`, two-block stack, marked-region push) with
  **9/9 executed skills `SUCCESS`**, `NOMINAL` final safety, zero contact
  faults, and clean runtime privileged boundaries; case wall mean 285.44 s,
  peak process-tree RSS 4592.69 MiB. Four reset recoveries from host-contention
  monitor stalls and all attempts are preserved (80 attempt JSON files total;
  12 under the final manifest including 7 `ESTOPPED` failures retried with
  fresh stacks); no safety thresholds were relaxed.
- Bounded live runtime qualification (real pinned models, one fresh privileged
  stack, seed 1009, evaluator-only physical checks) passed: `pick`/`place`
  `SUCCESS` and all independent physical checks true in 516.31 s
  (lift 0.1622 m, transport 0.1958 m, container floor/XY/neighbor/settling
  checks, final `NOMINAL`, zero contact faults, rendering 106 frames/zero
  failures, runtime boundary clean before/after); one pre-manipulation startup
  host-pause stale latch was recovered only by explicit reset (0.377 s).
  Focused live cancellation, deliberate e-stop/explicit-reset, and genuine
  stale-stream monitor-fault tests also passed. The frozen 80-episode
  full-family manifest (`a306bdac0d08fdebb79133daf2a5497a68ae17c20101850bbd4076836e901c80`)
  and independent evaluator/runner are implemented but the full cohort has not
  been executed; full live family validation remains outstanding.

### Local LLM symbolic planning and deterministic validation

- `embodied_task_planning` implements a ROS-independent planning core and thin
  `task_planner_node` exposing `/planner/plan_task` (`PlanTask`) in `PLAN`,
  `REPAIR`, and `EXTRACT_QUERIES` modes.
- Deterministic instruction analysis/reference resolution grounds supported
  scene-graph referring expressions (category/color/size, spatial relations,
  quantifiers/exceptions, protected objects, obstruction targets, containers,
  marked regions, relative placement, support stacks, size-ordered stack/arrange
  sequences, preservation constraints). Deterministic guards decide ambiguity/
  clarification, targeted perception queries, missing/uncertain observations,
  contradictory constraints, impossible geometry, unsafe/unsupported requests,
  and holding preconditions before any LLM call; these outcomes are
  authoritative and non-executable.
- Strict Pydantic v2 schemas (`extra="forbid"`, discriminated unions) and
  request-specific schema filtering restrict the local model to catalog skills,
  strict symbolic parameters/destination kinds, exact scene IDs, and no raw
  poses/coordinates/code/shell/joint commands (`reach` and `table_pose` are
  excluded from the LLM schema). The local loopback Ollama client verifies the
  model digest, uses schema-constrained JSON with `think:false`, bounded
  retries/timeouts/context/output, cancellable socket-abort requests that
  discard late output, and explicit model unload; remote endpoints are rejected.
- Deterministic symbolic-state simulation and validation enforce gripper/
  holding preconditions, placement/container/region/support/relative geometry,
  stack ordering/overlap, protected objects, goals/constraints, and reach/
  capacity limits. Invalid plans are rejected; up to two bounded repairs use
  compact exact-grounded requirements and schema-valid step patterns while
  preserving attempts/errors/traces. Independent evaluator metrics in
  `embodied_eval.planning_metrics` score frozen cases without importing the
  planner.
- Frozen development evaluation (46 cases, 20 families: 28 feasible/PLAN and 18
  deterministic clarification/perception/infeasibility/unsafe cases) compares
  two compact CPU models on the same frozen manifest with separate calibration
  tuning. Selected `qwen2.5:1.5b-instruct` achieved 43/46 (93.5%) frozen
  outcomes and 25/28 feasible plans, versus comparison `qwen3:1.7b` at 46/46
  (100.0%) and 28/28 feasible plans; `qwen3:1.7b` had higher mean latency
  (37.5 s vs 31.3 s) and peak RSS (6138 MiB vs 2537 MiB), so the lower-resource
  model remains the default while both comfortably exceed the 70% threshold.
  Real-model ROS validation passed all 10 checks; failures/attempts and
  independently validated deterministic guards (18 cases, no LLM call) are
  preserved.
- `task_planner_node` supports feedback phases, scene subscription/service
  fetch, staleness/version/reset checks, `BUSY`, real cancellation, deadlines,
  and `SCENE_CHANGED` rejection of late results when the scene changes during
  inference. Real-model ROS validation verifies schema-constrained planning,
  busy/stale/scene-change handling, cancellation/timeout late-response
  discarding, unavailable server/model handling, deterministic safety guards,
  and runtime interface boundaries (no skills/motion/actuator/privileged
  interfaces).
- Deterministic guarded outcomes do not require model inference; planning
  outputs are symbolic and are not executed by the planner node. Full live
  perception→planning→executive integration and full-family live manipulation
  validation remain future work; the Smoke 12 profile was subsequently executed
  in bounded batches (host-stall-dominated; see BENCHMARKS.md), while all
  larger benchmark profiles and held-out evaluation remain **NOT RUN**.

### Reactive behavior-tree executive and bounded recovery

- `embodied_executive` provides a ROS-independent `py_trees` behavior-tree core
  and thin non-blocking ROS 2 `executive_node` exposing
  `/executive/execute_instruction` (`ExecuteInstruction`), `/bt/snapshot`
  (`GetBehaviorTreeSnapshot`), `/executive/status` (`TaskStatus`), and
  event-driven feedback/result fields for validated plans, recovery, goal
  verification, safety outcome, timings and traces. A read-only
  `/skills/get_state` (`GetSkillState`) service on `skill_server_node` supports
  holding/scene reconciliation. `py_trees_ros` is not installed; thin custom
  asynchronous `rclpy` adapters drive non-blocking action/service polling and
  late-result token invalidation.
- Deterministic trees are built only from independently validated symbolic
  plans. Each step subtree checks fresh `NOMINAL` simulator/monitor safety,
  preconditions, scene freshness (reusing usable current observations or
  requesting targeted re-perception), deterministic runtime step revalidation
  (catalog, parameters, observed objects, holding consistency, protected
  objects, constraints), dispatches the existing catalog skill through
  `/skills/execute`, verifies postconditions from fresh observations without
  blindly repeating completed physical skills, and updates execution context.
- A root supervisor guard reacts to cancellation, wall/simulation deadlines,
  safety degradation/staleness and reset-generation inconsistency. Failures map
  through configurable ordered recovery chains with global budgets that persist
  across tree rebuilds: bounded retries, targeted/inventory scene refresh,
  alternative grasp candidates, motion replanning, high-level `REPAIR`
  re-planning preserving original goals/constraints/completed steps, bounded
  clarification propagation, explicitly authorized safe termination gates, or
  explicit structured failure. Emergency stops are never auto-cleared; fatal
  safety codes attempt no automatic motion. Cancellation is accepted at every
  stage, propagates to active actions, and invalidates late results.
- Final success requires independent verification of original goal predicates
  and constraints against a fresh perception-derived scene graph and reconciled
  holding state; unavailable or carried-over observations remain uncertain,
  `do_not_move` is never claimed from unobserved stationarity, and disabling
  closed-loop verification only produces an explicitly labeled
  `SKIPPED_UNVERIFIED` result (default configuration retains verification).
  `recovery_enabled=false` disables recovery chains while retaining mandatory
  safety; `validator_enabled=false` is rejected.
- Evaluation-only fault injection lives solely in `embodied_eval.fault_injection`
  (transport-boundary proxies for temporary perception failure, corrupted
  planner responses, stale/obstacle-mutated scene graphs; recording helpers;
  and an eval_mode-gated `/sim_eval/inject_fault` simulator client/service for
  physical displacement, velocity disturbance and controlled gripper release).
  Autonomous packages never import the evaluator or call `/sim_eval/*`.
- Verification includes deterministic core and fault-injection/metadata tests,
  static boundary tests, mock-ROS integration tests covering nominal,
  clarification/infeasibility, busy/cancel/follow-up, recovery/verification
  ablation, and genuine live qualification tooling with resumable case records,
  preserved attempts, resource sampling and separate evaluator metadata.
  Bounded development-seed live qualification passed **13/13 current cases**:
  nominal seed 1012 pick/place container (`SUCCESS`, 363.4 s, fresh `inside`
  verified) and seed 1049 relative `left_of` placement (`SUCCESS`, 418.5 s,
  fresh `left_of` verified; one preserved pre-completion host-pause `ESTOPPED`
  execution recovered via disclosed bounded operator reset with zero skill
  dispatches), plus all 11 evaluation-only fault scenarios (corrupted plan,
  temporary perception failure, stale scene, occlusion, unreachable grasp,
  obstructed motion, target/container displacement, slip, unexpected collision,
  and cancellation), with 43 attempt snapshots preserved and evaluator metadata
  per case. Full randomized nominal populations, repeated fault families and
  the frozen full-family manipulation cohort remain deferred/NOT RUN; bounded
  live evidence and limitations are recorded in [TESTING.md](TESTING.md).

### Unified system integration and benchmark infrastructure

- **Unified bringup and readiness:** `embodied_bringup/system.launch.py`
  composes `sim_node`, independent `safety_monitor_node`,
  `motion_service_node`, `perception_node`, `scene_node`, `skill_server_node`,
  `task_planner_node`, `executive_node` and `system_readiness_probe` with safe
  CPU-only defaults (`eval_mode=false`, 0.25 Hz camera, resource profile,
  bounded planner/perception/scene timeouts, model unload, optional
  proprioceptive held-grasp verification, auxiliary nice priority, optional
  RViz) and installed package-share configuration (profiles/scenarios
  included). `system_readiness_probe` publishes latched `/system/ready` and
  `/system/readiness_status` only after all required interfaces, joint-state
  liveness and nominal safety are observed, preventing pre-ready submissions.
  Existing subsystem launch files remain intact.
- **Instruction CLI:** `scripts/instruction_cli.py` waits for readiness, submits
  one natural-language instruction through `/executive/execute_instruction`,
  streams progress and prints structured/JSON results with trace ID/path,
  bounded timeout, result saving, SIGINT cancellation and distinct exit codes
  for success/clarification/infeasible/perception-needed/failure/timeout/
  cancellation/e-stop/scene-change/readiness error. It exposes no unsafe
  overrides and never executes model-generated code/commands.
- **Runtime reliability and protocol validation:** committed
  `config/benchmark_runtime.yaml` profile consumed explicitly by the runner and
  unified launch (camera/timeouts/keep-alive/executive tick/auxiliary nice and
  single-thread BLAS/OpenMP/OpenCV caps plus `LP_NUM_THREADS=2` and
  `TOKENIZERS_PARALLELISM=false`), explicit thread-environment propagation to
  launch/fault proxies/CLI, planner thread count from `config/planning.yaml`,
  CPU-only Ollama warmup with post-load affinity/nice re-application to both
  the server and spawned `llama-server` runner, harness/CLI/evaluator affinity
  off the reserved safety CPU, actual process-tree affinity/nice/thread audit,
  per-CPU utilization and `/clock`/`/joint_states`/`/tf` arrival-gap evidence,
  and post-read `/proc` CPU sampler timing.
  `scripts/validation/benchmark_protocol_validation.py` statically validates
  scenario/selector/protected-object/instruction/criteria consistency,
  pre-satisfied goals, expected-outcome/fault-probe rules, evaluation-mode
  metadata and documented profile overlaps. Corrected Smoke v2 supersedes v1
  with explicit per-seed corrections and exact field-level diff artifact while
  preserving executed/refrozen v1 manifests; evaluator/accounting now enforces
  independent outcome categories, pre-satisfied/no-state-change invalidation,
  relative relation support, fault-probe invocation guards and separate
  first-attempt/retry category counts.
- **Versioned benchmark protocol and manifests:** strict schema/hash validation
  (`embodied_eval.benchmark_manifest`) and frozen manifests under
  `benchmarks/manifests/` for the consolidated 80-episode physical manipulation
  successor (earlier frozen manifest/hash `a306bdac…` preserved untouched),
  full-system instruction Smoke (12 development), Standard (50 held-out) and
  Extended (100 held-out, ≥10 families), deferred 20 nominal instructions, 33
  repeated evaluation-only fault scenarios and validated ablation
  configurations (recovery, closed-loop verification, non-executing plan
  validation boundary, evaluator-only privileged oracle localization,
  motion-planning backend, development vs held-out arrangements). Held-out
  seeds 9001–9100 remain reserved and rejected in development execution mode;
  duplicate IDs/missing fields/split overlaps/incompatible hashes are rejected.
- **Resumable bounded runner and independent system evaluator:**
  `scripts/validation/system_benchmark_runner.py` supports suite/profile/family/
  episode selection, bounded batches (1–3, default 1), pending listing,
  dry-run, resume, explicit retry/force requalification preserving old attempts,
  host preflight/scheduler canary and runtime tuning, unique preserved
  attempts, readiness/host-stall failure categories, compatibility checks on
  resume and first-attempt/retry/final aggregate accounting with operator
  resets and fault-injection metadata disclosed separately.
  `embodied_eval.system_metrics` independently evaluates physical/task outcomes
  from evaluator-only ground truth or a fresh post-instruction public scene
  graph in `eval_mode=false` (geometry/inside-relation checks, no privileged
  interfaces), separates autonomous self-report from independent task success,
  treats safe rejection/failure as valid safe handling but not task success,
  and aggregates explicit-denominator metrics for manipulation, planning/
  repair, skills/recovery, safety/contacts, constraints, latencies and
  resources without fabricating results.
- **Verified boundary and bounded audit evidence:** architecture checks enforce
  privileged/evaluator/fault-injection isolation and held-out gating for new
  bringup/CLI/runner/manifest/evaluator components. The default `eval_mode=false`
  unified startup audit passed (all nine nodes, readiness, nominal safety, zero
  privileged services/topics/autonomous clients, clean shutdown, no orphan
  processes) and one bounded end-to-end live qualification episode passed on
  development seed 1012 with real local models, fresh public scene-graph
  independent evaluation, final `NOMINAL` safety and clean shutdown (prior
  host-stall attempts preserved; no thresholds weakened).
- **Full-system Smoke 12 execution:** the original frozen development Smoke
  manifest (`full_system_instruction_smoke_v1`, executed hash `b4395f69…`
  archived; refrozen hash `88209efb…` also archived) was attempted in bounded
  one-episode batches with 31 preflight reports (18 pass, 13 host-stall blocked
  without consuming attempts), 12/12 scheduled episodes attempted, 18 preserved
  attempts (12 first attempts + six allowed one-time pre-instruction retries
  exhausted), 12/12 terminal records. Outcomes: `success=1` (seed 1002
  independent `left_of` already true initially vs autonomous
  `PERCEPTION_NEEDED` discrepancy), `failed=7`, `error=3`, `safety_stopped=1`;
  0 `safe_termination`/timeout/cancelled/interrupted/not_run; 6/12 instruction
  submissions, 0 skill executions, 0 contact faults, 0 operator resets, 0
  auto-cleared e-stops. External WSL2 host stalls affected 18/18 attempts (max
  gap 4.7431 s; 10 primary `HOST_SCHEDULING_STALL` episodes); results are
  documented honestly in [BENCHMARKS.md](BENCHMARKS.md) and are not a
  reliability estimate. Smoke-exposed reporting defects (fault-injection
  aggregate count, host-pause count, explicit error ratio, instruction-submitted
  metadata) were fixed with regression tests. Corrected Smoke v2
  (`full_system_instruction_smoke_v2`, manifest version 2) replaces the
  protocol-invalid v1 definitions with explicit per-seed corrections,
  evaluation-mode metadata and fault-probe invocation accounting; executed and
  refrozen v1 manifests remain archived with an exact field-level diff artifact.
  Corrected Smoke v2 live execution is **BLOCKED/PARTIAL** by persistent
  external WSL2 host scheduling stalls. The bounded run under the preserved
  executed manifest (`0929837f…`) attempted seeds 1001–1003 (3 first attempts, 0 retries) and
  stopped per bounded host-stall rule after three consecutive
  `HOST_SCHEDULING_STALL`/host-pause latch episodes: 1001/1002 readiness
  `joint_state_stale` latches (scheduler max 2.0009/0.8203 s; no instruction);
  1003 readiness nominal/instruction submitted then monitor `ESTOP` on
  `clock_stall`/`joint_state_stale 2.515 s` during initial observation
  (scheduler max 3.1063 s; stream max gaps 3.068–3.084 s); graceful supervised
  CLI cancellation (`CANCELLED` 617.087 s; wall 660.367 s), clean shutdown,
  outcome `infrastructure_interruption` (3/12), 9/12 not_run (seeds 1004–1012
  exact pending first attempts), 0 task success/failure, 0 skills/contact
  faults/operator resets. Added signal-safe supervisor
  (`scripts/benchmark_runner_supervised.py`) + five regression tests without
  changing manifest hash; pre-final archived attempt under `5cd763e5…`
  preserved. Consolidated 80-episode cohort, deferred nominal/fault
  populations, Standard/Extended profiles, ablations and held-out evaluation
  remain **NOT RUN**; held-out seeds 9001–9100 untouched.
- **Host-conditioned runtime diagnostics and stabilization gate (failed /
  BLOCKED):** committed fixes with regression tests: post-read `/proc`
  timestamp sampler accounting (the preserved `peak_tree_cpu_cores=11.546` on
  8 CPUs was a sampling artifact under host stall), Ollama placement matching
  the spawned `llama-server` runner as well as `ollama serve`,
  `TOKENIZERS_PARALLELISM=false` (eliminating an 8-thread tokenizer rayon
  pool), and harness/CLI/evaluator affinity off the reserved safety CPU while
  keeping the launch parent on the full mask. Bounded diagnostics using
  development scenes only measured independent native per-CPU canaries, host
  Windows memory/CPU, process/thread affinity/CPU, real `/clock`,
  `/joint_states`, `/tf` stream gaps and safety-monitor events. Findings:
  host free physical RAM (~0.8–1.2 GB at guest idle) fell to 18 MB during
  startup (host physical load 99%, CPU 100%); controlled load produced
  non-monotonic episodic multi-second all-CPU pauses; real local model warm-up
  produced 1.6–2.96 s all-CPU canary stalls; MuJoCo EGL/llvmpipe
  `CameraRenderer` construction in `sim_node`'s render-worker thread could hold
  the Python GIL 0.56–1.26 s (offline probe), blocking same-process physics/
  state publication. The bounded gate failed: readiness 23.45 s, startup
  stream gaps `/clock` 3.0531 s, `/joint_states` 3.1151 s, `/tf` 3.1637 s,
  `sim_node` 2.911 s control-step slow phase, monitor `joint_state_stale`
  1.170 s FAULT then `ESTOP`, CLI exit 5 before instruction submission; no
  perception started, no skills, clean shutdown rc 0 and no leftovers. No
  further live attempts were launched. The manifest set was refrozen once to
  bind the diagnostic runtime fixes (software `f91742d5…`, config
  `148b8e4b…`, Smoke v2 `39998020…`; preserved executed hash `0929837f…`
  archived with untouched runs, zero semantic field diff).
- **Process-isolated headless rendering implemented and verified (offline +
  ROS); post-isolation live gate still BLOCKED by external host:** the validated
  default now spawns a renderer child (`simulation.rendering.backend: process`)
  that owns its MuJoCo model/mirror data/EGL context, receives immutable
  value-copied snapshots, drops stale reset-generation/scenario frames, reloads
  the model in the same process on scenario reset, bounds startup/shutdown/
  crash handling with diagnostics/no auto-restart loop, and pins its threads
  away from the reserved safety CPU with forced `LP_NUM_THREADS=2` and
  single-thread math/vision caps. Offline tests verified bit-exact RGB/depth/
  camera pose/calibration/timestamp equivalence, 0.601 s child startup, 377.0 ms
  frame latency vs 378.1 ms direct, parent heartbeat 0 ms vs 14.5 ms control,
  child RSS 474.4 MiB, 6 child threads on CPUs 1–7, latest-only/reload/crash/
  cleanup behavior; a `sim_node`-only ROS probe recorded 809 `/clock`, 808
  `/joint_states`, 808 `/tf` with max gaps 32.1/32.0/32.4 ms, 14 frames at
  2.068 Hz, zero failures, no slow phases/traceback; ROS crash isolation kept
  clock/joints advancing and safety services <0.5 s with no auto-restart, fresh
  renderer PID after explicit reset. A host-resource preflight then blocked a
  full-stack retry without launch (Windows host free physical RAM
  1186.5–1309.8 MiB of 15676.8 MiB, physical load 91–92%, commit headroom
  4273 MiB, host CPU mean 34.2%/max 49.3%, no WSL2 thermal telemetry; guest
  MemAvailable 7644.5 MiB, runner canary 43.7 ms). All manifests were refrozen
  once after final rendering changes with zero semantic diff (software
  `8f3a3042…`, config `5c0ea901…`, Smoke v2 `e4c7ebd6…`; previous `39998020…`,
  executed `0929837f…`, pre-final `5cd763e5…` and all runs preserved); no
  episodes were executed under the final manifest. External host remediation
  (adequate physical RAM/CPU/thermal headroom, no heavy paging) remains the
  prerequisite; all benchmark suites and held-out evaluation remain **NOT RUN**.

## Planned capabilities

### Benchmark execution and held-out evaluation

- Execute the frozen consolidated 80-episode manipulation cohort, deferred
  nominal 20 and repeated fault 33 populations, Standard 50/Extended 100
  instruction profiles and configured ablations with preserved failure evidence
  and genuine independent evaluation once a host with adequate quiet physical
  RAM/CPU/thermal headroom is available (Smoke 12 was executed,
  host-stall-dominated; corrected Smoke v2 live execution is blocked/partial;
  details in [BENCHMARKS.md](BENCHMARKS.md)).
- Complete held-out evaluation on reserved seeds 9001–9100 only in explicit
  held-out evaluation mode; Standard (seeds 9001–9050) is a nested first-50
  subset of Extended (9001–9100). Held-out seeds remain untouched.

### Optional validation and platform work

- Validate GPU-accelerated PyTorch/inference resource profiles on hardware with
  available GPU memory and thermal telemetry; the v0.1.0 release is CPU-only
  validated.
- Consider a dedicated ROS evaluation/runner node if operational requirements
  justify it; the v0.1.0 release provides the independent evaluator library and
  bounded CLI runner/qualification tooling.
- Add first-class `py_trees_ros` integration only if the package is installed
  and verified; the thin asynchronous `rclpy` adapter is validated for v0.1.0.
