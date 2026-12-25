# Changelog

All notable changes to `embodied_agent` are documented in this file.

## [0.1.0] - 2026-12-25 — First public release

First stable public release of the training-free, language-guided robotic
manipulation and planning framework. The validated profile is Ubuntu 24.04 LTS,
ROS 2 Jazzy, Python 3.12 and CPU-only execution; optional GPU profiles remain
unvalidated. No model training, fine-tuning, paid API, cloud dependency or
physical robot hardware is required.

### Implemented

- **MuJoCo Franka Panda simulation and ROS 2 integration:** single live actuator
  owner `sim_node`, seeded procedural tabletop scenes, deterministic reset
  epochs, calibrated 640×480 RGB-D camera (`rgb8`/`32FC1`), TF/clock/joint-state
  streams, feedback trajectory and gripper controllers, contact classification,
  latched e-stop/explicit reset, and an eval-mode-only privileged boundary.
  Headless EGL/llvmpipe rendering is process-isolated by default in a spawned
  renderer child with a private MuJoCo model/mirror data/EGL context, immutable
  value-copied snapshots, latest-frame-only scheduling, generation/scenario
  filtering, in-process reset reload, bounded crash/shutdown diagnostics, no
  automatic restart loop, affinity away from the reserved safety CPU and forced
  thread caps.
- **Event-driven open-vocabulary perception:** pinned Grounding DINO Tiny +
  SAM 2.1 Hiera Tiny inference in a dedicated worker process, synchronized
  observation buffer, deterministic query/color/region logic, RLE masks,
  duplicate/nested handling, ambiguity metadata, targeted/inventory modes,
  bounded cancellation/timeout/restart behavior and evaluation-only exact
  ground truth.
- **RGB-D scene understanding:** calibrated back-projection, table plane,
  geometry/localization with uncertainty, hollow-interior and container
  decomposition, depth-derived unknown obstacles with robot exclusion,
  persistent tracking, deterministic spatial relations, validated Pydantic scene
  graphs and collision-scene conversion.
- **Collision-aware motion planning and safety:** Mink IK with multi-restart
  validation, isolated MuJoCo planning scene with explicit typed collision
  objects, carried-object planning geometry, MuJoCo collision checking, OMPL
  2.0.3 RRT-Connect and direct baseline, TOPPRA 0.6.11 timing/revalidation,
  reusable trajectory executor, independent `safety_monitor_node` and ROS
  motion services.
- **Reusable geometric manipulation skills:** grasp synthesis, placement,
  holding/release/retreat/push/stack skill cores, deterministic catalog export,
  `/skills/execute`, read-only `/skills/get_state`, holding-state reconciliation
  and controlled fixture plus live ROS validation.
- **Local symbolic task planning:** deterministic instruction grounding and
  ambiguity/impossibility/unsafe guards before generation, strict Pydantic
  schemas over the catalog, loopback-only local Ollama client with digest
  verification and schema-constrained output, symbolic state validation,
  bounded repairs, late-result/cancellation handling and `/planner/plan_task`.
- **Reactive behavior-tree executive:** `py_trees` core with thin non-blocking
  ROS adapters, runtime revalidation, bounded recovery chains, fresh-observation
  goal/postcondition verification, cancellation, safe termination, traces and
  `/bt/snapshot`, plus evaluation-only fault injection in `embodied_eval`.
- **Unified system and evaluation:** `system.launch.py` bringup with readiness
  probe, user-facing instruction CLI, versioned hash-bound frozen manifests,
  resumable bounded benchmark runner, host preflight/resource/stream auditing,
  independent perception/scene/planning/system metrics, public-scene
  `eval_mode=false` independent evaluation, evaluation-only fault proxies and
  bounded qualification tooling.
- **Release hardening and documentation:** public/private boundary audit,
  portable repository-relative manifest history, verified licensing/attribution
  audit (`docs/ATTRIBUTION.md`), documentation-link/media tests, professional
  architecture/setup/interfaces/testing/benchmarks/troubleshooting/roadmap
  documentation, curated genuine demonstration media, released source under
  Apache-2.0, and annotated `v0.1.0` tag.

### Verified results

These are genuine component validations and bounded qualifications, not a
full-system held-out benchmark; protocols, preserved failures and sample sizes
are in `README.md`, `docs/TESTING.md` and `docs/BENCHMARKS.md`.

- RGB-D calibration max noise-free back-projection error **1.504 mm** (target
  ≤2 mm); rendered depth error ≤0.0002 mm.
- Mink IK **40/40**; OMPL RRT-Connect **50/50** obstacle-free and **50/50**
  obstacle frozen cases planned, timed and executed via ROS with zero unintended
  contacts/collisions/safety escalations; carried-object controlled transport
  succeeded.
- Perception final validation **40/40** frozen ROS scenes; core recalls block
  family 98.6% (71/72), cube 100% (54/54), rectangular block 94.4% (17/18),
  cylinder 88.6% (39/44), container 97.5% (39/40); overall precision 54.3%,
  recall 84.1%; matched-mask IoU mean 0.970; targeted queries 6/6; safety and
  concurrency checks 12/12.
- Scene understanding **40/40** offline scenes, 219/238 visible reference
  instances matched (92.0%), XY median 4.04 mm (p95 6.48 mm), height median
  0.030 mm, support accuracy 100%, spatial-relation conditional accuracy 97.23%
  with zero contradictions, 19/19 unmatched ground-truth instances covered by
  conservative unknown obstacles; live perception→scene→motion **20/20** with
  zero unintended contacts; tracking 10/10 synthetic plus live three-update
  sequence.
- Controlled physical manipulation fixture **76/80 (95.0%)** with all family
  thresholds met (disclosed non-autonomous fixture); fresh perception-driven
  live ROS pilot **5/5 cases / 9/9 skills SUCCESS**; bounded one-episode runtime
  qualification **1/1 SUCCESS** (516.31 s).
- Local symbolic planning on a frozen 46-case/20-family development set:
  selected `qwen2.5:1.5b-instruct` **43/46 (93.5%)** outcomes correct, feasible
  plans 25/28, post-repair semantic valid 89.3%, wall mean 31.3 s, peak Ollama
  RSS 2537 MiB; comparison `qwen3:1.7b` 46/46 (100.0%) at higher resource cost
  (wall mean 37.5 s, peak RSS 6138 MiB); calibration 8/8 both; real-model ROS
  validation 10/10 checks.
- Behavior-tree executive bounded qualification **13/13 current cases PASS**
  (2/2 nominal real-model flows + 11/11 evaluation-only fault scenarios; 43
  preserved attempt snapshots; one disclosed nominal operator reset for a
  pre-completion host-pause stop).
- Unified-system bounded qualification on development seed 1012
  (`basic_pick_place`, `eval_mode=false`, real local models) **PASS** in
  461.5 s episode / 404.9 s CLI: autonomous pick/place `SUCCESS`; independent
  fresh public scene-graph geometry/floor/`inside` evaluation passed without
  privileged ground truth; final safety `NOMINAL`, zero contact faults, zero
  operator resets, clean runtime boundary.
- Process-isolated headless renderer: offline equivalence and GIL isolation
  verified (child startup ~0.60 s, 320×240 frame ~377 ms vs ~378 ms direct,
  bit-exact RGB/depth, 0 s parent heartbeat gap vs ~14.5 ms control, child RSS
  ~474 MiB); `sim_node`-only ROS continuity probe had max `/clock`/
  `/joint_states`/`/tf` gaps 32.1/32.0/32.4 ms, 14 frames at 2.068 Hz and zero
  failures; ROS crash-isolation test verified safety services <0.5 s, no
  auto-restart and fresh renderer PID after explicit reset.
- Final v0.1.0 verification (2026-12-25): Ruff check/format clean (295 files);
  **521 unit**, **50 architecture**, **16 headless simulation**, **12 render**,
  **45 non-render/non-model integration**, and **2 real-pretrained-model tests**
  passed; `colcon build --symlink-install` built 10 packages; `colcon test` /
  `colcon test-result --verbose` passed **22 tests / 0 errors / 0 failures / 0
  skipped**; manifest `verify` passed (all 8 frozen manifests, protocol
  validation and overlap audit); documentation links/media/history checks
  passed; `git diff --check` clean; CI workflow verified on `main`.

### Known limitations and deferred benchmarks

- Full-system **Smoke 12** execution was host-stall-dominated (12/12 terminal
  episodes, 18 preserved attempts, 1/12 independent task success from a
  pre-existing spatial relation, zero skill executions) and is not a reliability
  estimate. Corrected Smoke v2 passes static protocol validation but live
  execution is **BLOCKED/PARTIAL** (3 `infrastructure_interruption`, 9 `not_run`
  under the preserved executed manifest; final refrozen manifest has 0
  attempts). The consolidated 80-episode physical cohort, deferred nominal 20,
  deferred fault 33, Standard 50, Extended 100, configured ablations and
  held-out evaluation remain **NOT RUN**; held-out seeds `9001–9100` are
  untouched.
- Live benchmark retry requires adequate external host resources: quiet
  physical RAM headroom (recommended ≥6–8 GiB free on a ≥32 GiB host), no heavy
  paging/commit pressure, quiet loaded scheduler canary (<0.25 s) and verified
  thermal headroom. The post-isolation preflight measured 1186.5–1309.8 MiB
  free Windows physical RAM, 91–92% physical load, 4273.4 MiB commit headroom
  and no WSL2 CPU thermal telemetry, correctly blocking launch.
- Perception precision is modest (54.3%), model inference is slow on CPU and
  box-prompted masks are single-view; scene reconstruction suffers occlusion,
  symmetry-yaw ambiguity and unobservable free space; skills are conservative in
  clutter; host scheduling stalls can trigger conservative independent-monitor
  e-stops; simulation safety is not hardware certification; GPU execution and
  CPU thermal telemetry remain unvalidated/unavailable; optional `py_trees_ros`
  is not installed; OMPL emits benign shutdown leak diagnostics; SAM 2.1 emits a
  Transformers model-type warning; no safety threshold, stale timer, canary,
  seed, success criterion or retry policy was weakened to mask limitations.
- Full third-party dependency/model/asset attribution and license evidence is in
  `docs/ATTRIBUTION.md`; model weights and fetched assets are not committed.

## Pre-release milestone details

The feature-based records below preserve the detailed incremental engineering
history of the release (all incorporated into `v0.1.0`). Earlier entries may
reference the hashes or test counts valid at their time.

#### Pre-release — Process-isolated headless rendering

#### Added / changed

- **Process-isolated renderer boundary:** the validated `sim_node` headless CPU
  rendering path now uses a spawned renderer process
  (`simulation.rendering.backend: process`) instead of an in-process thread.
  The child rebuilds its own MuJoCo model from compiled scene XML and owns a
  private mirror `MjData` and EGL/llvmpipe context; the parent sends only
  value-copied immutable snapshots (`qpos`, `qvel`, simulation/stamp time,
  reset generation, sequence, scenario name/hash, expected camera pose) over a
  pipe and receives frame bundles. The legacy in-process `RenderingWorker`
  thread is retained for compatibility/unit tests; configuration
  load/validation rejects the thread backend and requires `latest_frame_only:
  true` plus positive startup/shutdown timeouts (defaults 60 s / 5 s).
- **Bounded queue, reset reload and failure handling:** the parent holds at most
  one latest pending snapshot, drops superseded frames and stale reset-
  generation/scenario results, sends in-process model/context reloads to the
  same renderer process on scenario reset, and records process/startup/
  reload/affinity/exit diagnostics. Renderer startup failure, timeout,
  reload failure and runtime exit are bounded with no automatic restart loop;
  explicit scenario reset replaces a failed renderer. Shutdown sends a pipe
  stop request, joins the manager with a bound, escalates terminate→kill only
  if needed, and records child exit without orphan processes; the child ignores
  `SIGINT` and arms parent-death termination.
- **Resource budget:** the renderer child is pinned away from the reserved
  safety CPU (CPUs 1–7 on an 8-logical-CPU placement host) with forced
  `LP_NUM_THREADS=2`, `MUJOCO_GL=egl`, and single-thread OpenMP/BLAS/MKL/
  NumExpr/vecLib/OpenCV caps applied before child interpreter imports; parent
  spawn temporarily applies the render CPU mask and environment then restores
  the simulator process state. The renderer manager thread uses render CPUs.
- **Diagnostics and interfaces:** `/diagnostics` `rendering` adds/reports
  `render_backend`, `render_process_id`, `render_worker_ready`,
  `render_startup_failed`, `render_startup_error`, `render_startup_s`,
  `render_reload_count`, `render_last_reload_s`, `render_worker_affinity`,
  `render_last_exit_code`, and `camera_frames_dropped_scenario` alongside
  existing queue/latency/publication fields. Topics, `rgb8`/`32FC1` encoding,
  intrinsics/TF, timestamp/observation semantics and calibration remain
  unchanged.

#### Verified behavior

- **Equivalence and GIL isolation:** offline tests measured child startup
  0.601 s (parent wait 1.132 s), 320×240 RGB-D frame 377.0 ms (RGB 332.0 ms +
  depth 43.7 ms) versus 378.1 ms direct, bit-exact RGB/depth arrays and
  identical camera pose/calibration/scenario/timestamps/sequence/depth
  statistics, child RSS 474.4 MiB (parent 403.2 MiB), and parent heartbeat
  maximum gap 0.0 s versus 14.5 ms for an independent control process pinned to
  the same CPU (previous in-thread construction stalls were 0.558–1.256 s). The
  child thread audit showed 6 threads (two `llvmpipe`) on CPUs 1–7 with the
  forced caps. A `sim_node`-only ROS probe recorded maximum `/clock`/
  `/joint_states`/`/tf` gaps of 32.1/32.0/32.4 ms, 14 frames at 2.068 Hz, zero
  failures, no slow phases and no traceback. ROS crash isolation verified
  clock/joint state and safety services (<0.5 s) continue after renderer
  `SIGKILL`, with no auto-restart and fresh renderer PID/frames after explicit
  scenario reset.
- **Tests:** Ruff check/format clean (295 files); **518 unit passed** (75
  deselected, 11 warnings, 52.37 s); **50 architecture passed** (12.76 s);
  **16 sim non-render passed** (55.65 s); **12 render passed** (49.27 s;
  includes 3 process-isolation tests and the ROS crash-isolation test);
  **45 integration non-render non-model passed** (220.60 s); `colcon build
  --symlink-install` 10 packages (63 s); `colcon test` 22 tests 0 errors/
  failures/skipped (38.1 s); manifest `verify` PASS; `git diff --check` clean.

#### Live gate result and manifest refreeze

- **Live host-gated stabilization remains BLOCKED:** a bounded preflight at
  2026-12-24T12:54:50Z found Windows host free physical RAM 1186.5–1309.8 MiB
  of 15676.8 MiB, host physical memory load 91–92%, available commit memory
  4273.4 MiB of 52488.8 MiB, host CPU busy mean 34.23%/max 49.3%, and no WSL2
  thermal telemetry; guest MemAvailable was 7644.52 MiB and the runner
  scheduler canary 43.7 ms passed, but host memory/load/thermal conditions
  required by the documented gate were not met. No full-stack stabilization
  launch or benchmark episode was attempted; Smoke attempts under the final
  manifest remain 0 consumed. Evidence is preserved under gitignored
  gitignored `artifacts/benchmarks/diagnostics/` and
  `artifacts/simulation/rendering_process/`.
- **Manifest refreeze:** all frozen manifests were explicitly refrozen once
  via the official tool after final rendering changes with **zero semantic
  field differences** (exact diff artifact
  `benchmarks/manifests/archive/smoke_v2_iso_refreeze_field_diff.json`), binding
  software hash
  `8f3a304201b00ad3f135aef57a77d56e0e8c539f10eeb7245e918ca26aa7c640`, config
  hash
  `5c0ea901fd800723deef0e08969a5fd5c89f88228f52876d2be0a160cf5b78ab`, and
  Smoke v2 hash
  `e4c7ebd68f18c0532a4c64d896c2297fed604b62e796025f030a3b4dc507e4c8`.
  Previous manifest `39998020…`, archived executed `0929837f…`, pre-final
  `5cd763e5…`, v1 `b4395f69…`, manifest history and all prior run evidence
  remain preserved. No episodes were executed under the final manifest; all
  larger suites and held-out seeds 9001–9100 remain **NOT RUN**.

#### Pre-release — Runtime diagnostics, thread/affinity/accounting fixes and host-conditioned gate

#### Fixed

- **CPU resource sampler accounting:** `scripts/validation/system_benchmark_runner.py`
  now records a monotonic timestamp immediately after reading each
  `/proc/<pid>/stat` and computes per-process CPU cores from those post-read
  timestamps; robust parsing handles spaces/parentheses in `comm`. This fixes
  the impossible `peak_tree_cpu_cores=11.546` (>8 logical CPUs) artifact
  observed under host stalls on the preserved seed-1003 attempt. New unit
  tests cover `/proc` parsing, post-read sampler timing bound and the
  Ollama process matcher.
- **Ollama runner placement:** placement matching now includes the spawned
  `llama-server` runner process in addition to the `ollama serve` supervisor,
  applying configured CPU affinity and nice to all server and runner threads.
- **Tokenizer rayon thread cap:** `TOKENIZERS_PARALLELISM=false` added to
  `config/benchmark_runtime.yaml`, `scripts/env.sh` and the perception worker's
  pre-import environment setup. Offline batch tokenization created 8 worker
  threads without the cap (1→9 process threads) and none with it (1→1).
- **Harness/CLI affinity isolation:** the benchmark runner main thread,
  instruction CLI, evaluator ROS client and sampler are pinned to auxiliary
  CPUs off the reserved safety CPU after the launch parent has been started
  with the full mask (so `sim_node`/`safety_monitor_node` still select CPU0).
  Affinity is restored after each episode for multi-episode runner processes.
  New unit tests cover mask derivation, affinity application and worker
  resource defaults.
- **Supervisor traceability:** `scripts/benchmark_runner_supervised.py` (an
  unhashed operational wrapper outside the manifest software map) now records
  its own script path and SHA-256 in interruption metadata. A regression test
  verifies wrapper identity.

#### Diagnostics and gate result

- **Host-conditioned stabilization gate failed (BLOCKED):** independent native
  per-CPU canaries, real `/clock`/`/joint_states`/`/tf` stream monitoring,
  Windows host memory/CPU telemetry and process/thread sampling were run on
  development diagnostic scenes without consuming benchmark attempts. Host
  free physical RAM (~0.8–1.2 GB at guest idle) fell to 18 MB during startup
  (physical load 99%, CPU 100%, commit headroom ~3.1 GB), real model warm-up
  took 50 s with all-CPU canary stalls up to 2.9584 s, and the unified stack
  reached readiness at 23.45 s before the monitor latched `joint_state_stale`
  at 1.170 s and `ESTOP`; startup stream gaps were `/clock` 3.0531 s,
  `/joint_states` 3.1151 s and `/tf` 3.1637 s, with `sim_node` logging a
  2.911 s `physics_control_step` slow phase while independent per-CPU canaries
  stayed ≤0.3444 s. The CLI exited `SAFETY_NOT_NOMINAL` (exit 5) before
  instruction submission; no perception started; shutdown rc 0 with no
  leftover processes. Controlled CPU-load windows produced non-monotonic
  episodic multi-second all-CPU pauses under host saturation.
- **In-guest GIL contributor:** offline probe showed MuJoCo headless EGL/
  llvmpipe `CameraRenderer` construction in the render-worker thread can hold
  the Python GIL for 0.56–1.26 s (heartbeat stalls 0.5584 s / 1.2556 s),
  blocking same-process physics/state publication in `sim_node`; frame renders
  released the GIL for most of their 0.42–0.74 s duration. Process-isolated
  rendering is identified as the required architectural follow-up.
- **Manifest refreeze and preserved evidence:** all frozen manifests were
  explicitly refrozen once to bind the committed runtime/thread/affinity fixes
  (software `f91742d5…`, config `148b8e4b…`, Smoke v2 hash `39998020…`) with
  zero semantic field differences; archived executed Smoke v2 manifest
  `0929837f…`, pre-final `5cd763e5…`, all run artifacts, manifest history,
  exact field-diff artifact
  (`archive/smoke_v2_diag_refreeze_field_diff.json`) and prior manifests are
  preserved. No episodes were executed under the refrozen manifest.
- **Verification:** Ruff check/format clean (293 files); **515 unit passed**
  (68.52 s, 71 deselected); **48 architecture passed** (16.62 s); **16 sim
  non-render passed** (108.06 s); **8 render passed** (52.76 s); **45
  integration non-render non-model passed** on final clean rerun (335.16 s;
  an earlier host-contended run had 43 passed and two timing-sensitive
  failures that each passed isolated); `colcon build --symlink-install` PASS
  (10 packages, 1 min 28 s); `colcon test` 22 tests 0 errors/failures/skipped
  (50.9 s); manifest verify PASS (live hashes, protocol validation, overlap
  audit); `git diff --check` clean. Larger suites and held-out seeds
  9001–9100 remain **NOT RUN**.

#### Pre-release — Runtime reliability audit, protocol remediation and corrected Smoke v2

#### Added / changed

- **Runtime reliability audit and committed tuning:** runner and qualification
  launch parity confirmed; previous Smoke v1 host stalls identified as external
  WSL2 scheduling pauses without weakening any safety threshold, stale timer,
  validation rule, collision margin, success criterion, model/prompt/threshold
  or seed. Added committed `config/benchmark_runtime.yaml` consumed explicitly
  by the runner and unified launch (camera/timeouts/keep-alive/executive
  tick/auxiliary nice plus `OMP/OPENBLAS/MKL/NUMEXPR/VECLIB/
  OPENCV_FOR_THREADS_NUM=1` and `LP_NUM_THREADS=2`), propagation to launch/
  fault proxies/CLI, `planner_num_thread` from `config/planning.yaml`,
  CPU-only Ollama warmup with post-load affinity/nice reapplied, process-tree
  affinity/nice/thread audit, per-CPU utilization and `/clock`/
  `/joint_states`/`/tf` arrival-gap evidence; `scripts/env.sh` defaults
  `OPENCV_FOR_THREADS_NUM=1` and the perception worker caps OpenCV threads and
  records it.
- **Static benchmark protocol validation:** new
  `scripts/validation/benchmark_protocol_validation.py` checks scenario/seed
  generation, selector/object/protected-object/destination/region existence and
  uniqueness, instruction parser support and attribute/color/relation
  consistency, criteria/instruction alignment, pre-satisfied goals,
  expected-status/classification consistency, evaluation-mode metadata,
  fault-probe triggerability/invocation rules and documented cross-profile
  overlaps; integrated into corrected Smoke build/freeze/verify and runner
  manifest loading. Preserved executed Smoke v1 fails with 87 findings covering
  all documented defect classes.
- **Corrected Smoke v2 manifest and exact diff:** new
  `full_system_instruction_smoke_v2` (manifest version 2, final hash
  `0929837f…`) replaces invalid v1 definitions with supported per-seed goals
  (right-of placement, supported sorting/cluttered/obstacle/stacking/relative
  instructions, existing protected object, dedicated `obstacle_pick_place` and
  `pushing_benchmark` scenarios, required fault-probe invocation rule) and
  explicit evaluation-mode metadata. Preserved executed v1 (`b4395f69…`),
  refrozen v1 (`88209efb…`) and intermediate refreezes remain in
  `benchmarks/manifests/archive/`; exact field-level differences are in
  `archive/smoke_v1_to_v2_field_diff.json`. Other frozen profile definitions
  were not modified or executed (hash rebinding only).
- **Evaluator and accounting remediation:** added `right_of`/`in_front_of`/
  `behind`/`near` relative relation support; pre-satisfied goals and missing
  required state change report `invalid_benchmark_case`; configured fault
  probes must be invoked/recorded for fault-handling success; independent
  outcome categories (`task_success`, `clarification_or_rejection`,
  `fault_handling_success`, `infrastructure_interruption`,
  `invalid_benchmark_case`, `task_failure`) with separate first-attempt/retry
  category counts and conditional denominators excluding infrastructure/invalid
  cases; generic runner exceptions with host-stall evidence or infrastructure
  secondary categories classify as infrastructure interruption.
- **Signal-safe supervised benchmark runner:** added
  `scripts/benchmark_runner_supervised.py` around the unchanged frozen runner
  (outside stored manifest software map; manifest hash unchanged). It isolates
  the runner session, intercepts outer SIGINT/SIGTERM/SIGHUP, cancels the active
  instruction CLI with SIGINT first, applies bounded SIGINT→SIGTERM→SIGKILL
  escalation, stops launch/proxy groups only for no-CLI/startup phases or at
  the overall bound, prevents default rclpy handlers from tearing down the
  evaluator context, preserves partial attempt directories/logs/trace/snapshot
  references, writes supervisor events/sidecars, classifies interrupted attempts
  as `infrastructure_interruption` with raw pre-supervisor values preserved,
  and refreshes aggregation. Added five regression tests covering CLI
  cancellation, stuck-CLI escalation, startup launch stop, partial metadata and
  argument forwarding.
- **Corrected Smoke v2 live execution status:** static protocol validation
  passes zero errors. The bounded run under the preserved executed manifest
  (`0929837f…`) attempted seeds
  1001–1003 (3 first attempts, 0 retries) and stopped per bounded host-stall
  rule after three consecutive `HOST_SCHEDULING_STALL`/host-pause latch
  episodes: 1001/1002 readiness `joint_state_stale` latches (scheduler max
  2.0009 s / 0.8203 s; no instruction submitted); 1003 readiness nominal/
  instruction submitted, initial observation attempt 1 failed
  `MISSING_OBSERVATION` after host stalls, monitor latched `ESTOP` on
  `clock_stall` + `joint_state_stale 2.515 s` (scheduler max 3.1063 s; stream
  max gaps 3.0679–3.0836 s), supervisor graceful CLI cancellation
  (`CANCELLED`/`CANCEL_GRACE_EXPIRED` at 617.087 s; wall 660.367 s), launch
  shutdown rc 0 and no invalid-context traceback. Aggregation: 3
  `infrastructure_interruption`, 9 `not_run`, 0 task success/failure, 0
  skills/contact faults/operator resets; first-attempt categories identical;
  retry attempts 0; seed-1003 peak load1 9.837, peak RSS 4197.48 MiB, min
  available 3283.47 MiB. Exact remaining first attempts: seeds 1004–1012;
  seeds 1001/1002 error retry-eligible under policy later. Preserved archived
  pre-final attempt under `5cd763e5…` remains with earlier host-stall/
  invalid-context evidence. Evidence under `artifacts/benchmarks/runs/
  0929837f…/`, `runs/5cd763e5…/`, `preflight_sessions/smoke_v2/`; status is
  BLOCKED/PARTIAL and not a manipulation reliability estimate.
- **Tests/verification:** Ruff check/format clean (292 files); **507 unit
  passed**; **48 architecture passed**; **16 sim non-render passed**;
  **8 render passed** (final isolated run; one parallel-run host clock-stall
  failure passed on isolated rerun); **45 integration non-render non-model
  passed**; colcon test 22/0/0/0; manifest verify PASS (live hashes, protocol
  validation, documented profile overlaps, manifest hash unchanged); `git
  diff --check` clean. Larger suites and held-out seeds 9001–9100 remain
  **NOT RUN** and untouched.

#### Pre-release — Full-system Smoke benchmark execution

#### Added / executed

- **Smoke 12 full-system benchmark execution:** executed the frozen
  `full_system_instruction_smoke_v1` profile (12 development seeds 1001–1012,
  all 11 instruction families; executed manifest hash
  `b4395f69a61cdfd8e867d81d5f4722ed6063354cfde00ce6ce68c06717727cde` preserved
  in `benchmarks/manifests/archive/`; current refrozen hash
  `88209efb34a51b2a18cfc145df4d0ae3d16ff9874b9b48dbd00955bdffcbc9b5`) in bounded
  one-episode batches with 31 recorded preflight sessions (18 passed, 13
  host-stall canary blocked without consuming attempts). 12/12 scheduled
  episodes attempted; 18 preserved attempts (12 first attempts + 6 allowed
  one-time pre-instruction retries exhausted); 12/12 terminal records
  (`complete=true`). Outcomes: `success=1` (seed 1002 independent `left_of`
  already true initially while autonomous returned `PERCEPTION_NEEDED`/0 steps),
  `failed=7`, `error=3`, `safety_stopped=1`; 0 safe_termination/timeout/
  cancelled/interrupted/not_run; 6/12 instruction submissions; 0 skill
  executions, 0 contact faults, 0 operator resets, 0 auto-cleared e-stops.
  External host scheduling stalls were recorded on 18/18 attempts (max gap
  4.7431 s; 238 gap events; 149 slow-phase events; 10 primary
  `HOST_SCHEDULING_STALL` episodes). Peak tree RSS 5119.62 MiB, min available
  memory 3216.3 MiB, peak load1 13.995, CPU max 11.57 cores; CPU thermal
  telemetry unavailable in WSL2. Per-family/per-episode outcomes, aggregation
  denominators and protocol findings are in
  [BENCHMARKS.md](BENCHMARKS.md#18-full-system-smoke-12-benchmark-execution-results).
- **Smoke-exposed reporting/metadata fixes with regression tests:** evaluator
  aggregation fault-injection episode count now requires actual injection
  metadata/truthy records (empty initialized `fault_injection=[]` no longer
  counted as 12/12; Smoke corrected to 0 actual metadata); host-pause failed
  episode count uses primary structured `HOST_SCHEDULING_STALL` category with
  legacy token fallback (Smoke corrected from 4 to 10 primary host-stall final
  episodes); end-to-end metrics include explicit `error` ratio; benchmark
  runner distinguishes `cli_invoked` from confirmed instruction submission
  (CLI pre-submission `SYSTEM_NOT_READY` failures no longer record
  `instruction_submitted=true`). No detection/segmentation thresholds, LLM
  prompts/models/repair thresholds, planner margins/collision policies, safety
  thresholds, task success definitions or seeds were changed. All eight
  manifests were refrozen preserving prior archives/history; preserved Smoke attempts were re-aggregated against the archived executed manifest
  with the corrected evaluator (raw pre-fix summary preserved).
- **Task-deadline classification and integration synchronization:** executive
  stage/recovery/postcondition timeouts now report `DEADLINE_EXCEEDED` rather
  than generic `TIMEOUT` whenever the task wall-clock deadline is the cause,
  with unit regression coverage for pre-tree skill-state, initial scene fetch
  deadlines, and final-result normalization of generic timeout codes under an
  expired task wall-clock deadline; the motion integration harness now synchronizes the motion
  planning scene reset generation before issuing plans instead of relying on a
  fixed sleep, preventing host-load races from misclassifying stale-start
  validation as `RESET`. No thresholds, retry limits, safety policies, success
  definitions or seeds changed.
- **Tests/verification:** Ruff check/format clean 288 files; **486 unit
  passed**; **48 architecture passed**; simulation non-render 15 passed + 1
  host-contention failure passed isolated; render **8 passed**; integration
  non-render non-model 43 passed + 2 host-contention failures passed isolated;
  colcon build 10 packages 2m5s; colcon test 22/0/0/0 1m11s; manifest verify
  PASS; `git diff --check` clean.
- **Known limitations:** Smoke evidence is host-stall-dominated and not a
  manipulation reliability estimate; 6/12 episodes never reached instruction
  submission; zero skill executions; live fault-injection proxy was not
  triggered; frozen protocol/scenario findings (seed 1002 pre-satisfied
  relation; seeds 1005/1009 criteria/scenario mismatches; seed 1006 missing
  physical selectors) are documented for future documented versioned revision,
  not altered. Consolidated 80-episode physical cohort, deferred nominal 20,
  deferred fault 33, Standard 50, Extended 100, ablations and held-out
  evaluation remain **NOT RUN**; held-out seeds 9001–9100 remain untouched.

#### Pre-release — Unified full-system bringup, instruction CLI and benchmark infrastructure

#### Added

- **Unified full-system bringup:** `embodied_bringup/system.launch.py` composes
  `sim_node`, independent `safety_monitor_node`, `motion_service_node`,
  `perception_node`, `scene_node`, `skill_server_node`, `task_planner_node`,
  `executive_node`, readiness probe and optional RViz. Safe CPU-only defaults:
  `eval_mode=false`, camera 0.25 Hz 640×480, `resource_profile=cpu_only`,
  planner `qwen2.5:1.5b-instruct`, bounded planner/perception/scene timeouts,
  `planner_keep_alive=0s` (duration-string default fixing integer parameter
  type failure in `task_planner_node`), auxiliary `nice 10`, configurable
  `held_grasp_visual_verification` (config default false) and trace control.
  On hosts with ≥8 logical CPUs, simulator physics/state and the independent
  monitor share a reserved safety CPU (`safety_core_placement=auto` or explicit
  CPU/disabled) while auxiliary nodes are pinned away from it
  (`auxiliary_cpus=auto`; smaller hosts safely fall back without pinning).
  Installed `share/embodied_bringup/config` includes the complete config tree
  (`profiles/` and `scenarios/`), avoiding source-tree dependence; existing
  subsystem launch files remain compatible.
- **Readiness probe (`system_readiness_probe`):** checks required action
  servers, services, best-effort `/joint_states`, latched safety/monitor status
  and a settle interval, then publishes latched `/system/ready` and structured
  `/system/readiness_status`. Diagnostics now report missing interfaces,
  blocking reasons, safety/monitor faults/messages, latch flags and
  failure-category hints, logging immediate safety-latch warnings and periodic
  progress while waiting.
- **Instruction CLI (`scripts/instruction_cli.py`):** public-interface client
  with readiness wait, structured human/JSON output, saved result including
  trace ID/path, bounded timeout (default/max 1500 s), SIGINT cancellation and
  distinct exit codes for all executive statuses plus readiness/usage errors;
  no unsafe overrides and no dynamic execution.
- **Benchmark protocol and frozen manifests:** `embodied_eval.benchmark_manifest`
  strict schema/hash/version validation and `scripts/validation/benchmark_manifests.py`
  builder/freezer/verifier with archive-on-refreeze/history. Eight versioned
  manifests under `benchmarks/manifests/`: consolidated 80-episode physical
  manipulation successor (legacy manifest/hash `a306bdac…` preserved untouched;
  composition/seeds unchanged; then-current hash `a5629e7e…`), full-system
  instruction Smoke 12 development, Standard 50 held-out (seeds 9001–9050,
  nested first-50 subset of Extended with identical per-seed assignment) and
  Extended 100 held-out (seeds 9001–9100, 11 families), deferred nominal 20,
  deferred repeated fault 33 (11 scenarios × 3), ablation suite 22 across six
  configurations/11 arms, and bounded qualification 1 (development seed 1012,
  `basic_pick_place`, `eval_mode=false`,
  `independent_evaluation_mode=public_scene_graph_fresh_observation`).
  Validation rejects duplicate IDs, missing fields, split/seed overlaps,
  invalid family/profile relationships, tampered/incompatible hashes, unsafe
  ablation definitions, held-out use in development mode and qualification
  configurations requesting privileged evaluation on the autonomous path.
- **Resumable bounded runner:** `scripts/validation/system_benchmark_runner.py`
  with suite/profile/family/episode selection, bounded batches 1–3 (default 1),
  `--dry-run`, `--list-pending`, `--resume`/`--no-resume`, explicit
  `--retry-failed`/`--force` (explicit requalification of incompatible prior
  records while preserving all old attempts), unique attempt records/run
  directories, config/software compatibility checks, immediate checkpointing,
  `preflight` subcommand and aggregate summary. Live episodes can run with
  explicit evaluator ground truth (`eval_mode=true`) or `eval_mode=false`
  public scene-graph evaluation. Host preflight records RAM/swap, load/
  runqueue, CPU pressure, stray autonomy/harness/ROS-daemon processes, Ollama
  placement/digest/loaded models, thermal availability and a bounded per-CPU
  scheduler canary, blocking clearly overloaded hosts; runtime tuning flags
  cover auxiliary/safety/Ollama CPU affinity and priority. In-run per-CPU
  scheduler-gap monitoring and simulator slow-phase logs provide host-stall
  evidence; readiness/episode failures are categorized
  (`HOST_SCHEDULING_STALL`, `SAFETY_LATCHED`, `READINESS_TIMEOUT`,
  `STARTUP_RACE`, `CODE_FAILURE`, `OTHER`). Ordinary benchmark runs and the
  executive never reset e-stops; a qualification-only startup helper permits
  at most one explicit recorded operator safety reset during startup readiness
  before instruction submission after a verified host-pause monitor latch,
  only when robot stationarity, idle/empty skill state and idle executive are
  confirmed, and never during active instruction/motion.
- **Independent system-level evaluator:** `embodied_eval.system_metrics` with
  independent physical/task evaluation from evaluator-only ground truth or an
  `eval_mode=false` fresh post-instruction public scene graph (target/container
  geometry, footprint containment, floor height and `inside` relation checks in
  `embodied_eval.public_scene_metrics`, no privileged interfaces), explicit
  `evidence_source`/`privileged_ground_truth_used` labeling,
  autonomous-vs-independent result distinction, safe refusal/fault-handling
  distinction from task success, protected-object constraints, explicit-
  denominator first-attempt/retry/final accounting, conditional manipulation/
  plan/skill/recovery/collision/constraint metrics, latency/resource statistics
  and NOT_RUN/NOT_MEASURED honesty.
- **Bounded unified audit/qualification tooling:** `scripts/validation/system_qualification.py`
  `preflight`, `startup-audit`, `run-qualification`, `summarize`; archived
  prior invocation/audit artifacts, preflight block detection and full
  qualification check evaluation (all 28 checks passed on the successful
  qualification episode).
- **Tests/docs:** unit tests for bringup/resource/argument validation, runtime
  affinity explicit placement, CLI parsing/status mapping/result handling,
  manifest schema/hash/split gating and qualification eval-mode requirement,
  runner dry-run/resume/retry/force-requalification/preflight/failure
  classification/accounting, public-scene and ground-truth system evaluator/
  denominators; architecture boundary checks; updated README, architecture,
  interfaces, setup, testing, benchmarks, roadmap, troubleshooting and
  changelog.

#### Validated

- Local verification: `ruff check .`/`ruff format --check .` PASS (288 files);
  **481 unit passed** (71 deselected, 53.76 s); **48 architecture passed**
  (13.26 s); **16 non-render simulation/controlled-skill passed** (54.86 s);
  **8 render passed** (28.30 s); **45 non-render non-model integration passed**
  together (208.38 s); real pretrained-model tests **2 passed** (152.24 s);
  `colcon build --symlink-install` **10 packages** (1 min 11 s); `colcon
  test`/`colcon test-result --verbose` **22 tests, 0 errors/failures/skipped**
  (10 packages, 1 min 5 s).
- Default `eval_mode=false` unified startup audit **PASS**: all nine nodes
  present, `/system/ready` true (20.4 s from preflight start including 5 s
  scheduler canary), safety/monitor `NOMINAL`, zero privileged services/topics,
  zero autonomous privileged clients, clean shutdown with no remaining autonomy
  processes (27.2 s total audit wall).
- Bounded end-to-end instruction qualification **PASS — COMPLETE** on
  development seed 1012 (`basic_pick_place`, real local
  `qwen2.5:1.5b-instruct`, `eval_mode=false`, manifest hash `03a55da6…`,
  461.5 s episode / 404.9 s CLI): readiness nominal with no operator resets or
  startup latches; autonomous validated 2-step pick/place plan and both skills
  completed; fresh goal verification `inside(scene_obj_0004->scene_obj_0003)`
  at scene version 2; independent evaluation from the fresh post-instruction
  public scene graph (`privileged_ground_truth_used=false`) passed geometry,
  container interior footprint, floor tolerance and `inside` relation checks;
  final safety `NOMINAL`, zero contact faults, trace + `/bt/snapshot`, runtime
  boundary clean before/after/final, clean shutdown with no remaining autonomy
  processes. Host scheduling stalls were recorded honestly (scheduler monitor
  max gap 3.68 s) without a safety latch on the successful attempt; earlier
  preserved attempts document two startup host-pause readiness timeouts and one
  safe host-pause `ESTOPPED` stop, and one noisy preflight canary blocked an
  additional launch without consuming an attempt. All benchmark profiles,
  cohorts, deferred populations, ablations and held-out evaluations remain
  **NOT RUN** at that time (Smoke 12 was subsequently executed; see the section
  above), and held-out seeds 9001–9100 remain untouched.

#### Known limitations

- Held-out seeds 9001–9100 remain reserved for explicit held-out evaluation only;
  development mode rejects them, and no held-out seed has been executed.
- The bounded end-to-end qualification is a single-case integration
  qualification, not a benchmark population; WSL2 external host scheduling
  stalls can conservatively trigger the independent monitor e-stop during
  startup or long inference and remain a deployment risk. Do not interpret the
  startup audit, bounded executive/qualification evidence as full-system
  benchmark performance.
- All benchmark profiles, the consolidated 80-episode physical manipulation
  cohort, deferred nominal/fault populations, repeated fault runs, ablations and
  held-out evaluation are **NOT RUN**; no full-system benchmark results are
  claimed. CPU thermal telemetry remains unavailable in WSL2, GPU profiles
  unvalidated, and simulation safety is not hardware-certified.

#### Pre-release — Reactive behavior-tree executive and bounded recovery

#### Added

- **Implemented `embodied_executive`:** ROS-independent `py_trees` behavior-tree
  core and thin non-blocking ROS 2 `executive_node` exposing
  `/executive/execute_instruction` (`ExecuteInstruction`), `/bt/snapshot`
  (`GetBehaviorTreeSnapshot`), `/executive/status` (`TaskStatus`),
  feedback, structured results and JSONL traces/snapshots. Because
  `py_trees_ros` is not installed, custom asynchronous `rclpy` adapters drive
  action/service polling, cancellation, deadlines and late-result token
  invalidation without blocking physics, safety or cancellation. Extended
  `ExecuteInstruction.action`; added `GetBehaviorTreeSnapshot.srv`,
  `GetSkillState.srv`, and `InjectSimFault.srv`.
- **Deterministic execution and runtime revalidation:** behavior trees are built
  only from independently validated symbolic plans; per-step subtrees check
  fresh `NOMINAL` simulator and independent-monitor safety, preconditions,
  scene freshness/usability/reset generation, deterministic step revalidation
  (catalog, parameters, observed object existence/geometry/reachability,
  holding consistency, protected-object drift, preserved constraints), dispatch
  existing catalog skills through `/skills/execute`, verify postconditions from
  fresh observations without blindly repeating completed physical actions, and
  update execution context. A parallel supervisor guard reacts to cancellation,
  wall/simulation deadlines, safety degradation/staleness and reset-generation
  inconsistencies. Holding/scene reconciliation uses the new read-only
  `/skills/get_state` (`GetSkillState`) service on `skill_server_node`.
- **Bounded recovery policy engine and safe termination:** configured ordered
  failure-to-action chains with global wall/simulation budgets that persist
  across tree rebuilds: bounded retries, targeted/inventory scene refresh,
  alternative grasp candidates, motion replanning, high-level symbolic `REPAIR`
  re-planning preserving original goals/constraints/completed steps with
  independent revalidation, clarification propagation, explicitly authorized
  safe-termination gates and structured failure. Fatal safety outcomes attempt
  no automatic motion recovery; e-stops are never auto-cleared. Safe termination
  checks fresh safety/monitor status, latch state, usable planning scene,
  budgets, holding policy and explicit policy authorization before dispatching
  only through the existing deterministic skill/motion pipeline; otherwise it
  stops and reports actual holding state.
- **Executive–planner/skill integration refinements:** the executive requests
  one independently validated `PLAN` directly (no `EXTRACT_QUERIES` pre-pass;
  standalone extraction mode remains available); CPU-only execution defaults
  to `held_grasp_visual_verification: false`, injects `visual_verification:
  false` for pick, and verifies pick holding state from proprioceptive evidence
  when no fresh graph update exists while keeping fresh post-placement/final
  verification mandatory; placement release waits boundedly for the measured
  post-command gripper width; bounded recovery handles transient observation
  retries and `PRECONDITION_FAILED` with two ordered targeted refreshes before
  symbolic replanning/safe termination.
- **Independent goal verification and ablations:** final success requires
  independent evaluation of original goal predicates/constraints from fresh
  perception-derived scene geometry and reconciled holding state; unavailable or
  carried-over observations remain uncertain and `do_not_move` is never claimed
  from unobserved stationarity. `recovery_enabled=false` disables recovery
  chains while retaining mandatory safety; `closed_loop_verification=false`
  labels results `SKIPPED_UNVERIFIED`; `validator_enabled=false` is rejected.
- **Configuration/launch/bringup:** added `config/executive.yaml`,
  `executive.launch.py`, configuration validation, package entry points and
  metadata; `config/simulation.yaml` declares the evaluation-only fault service.
- **Evaluation-only fault injection:** added `embodied_eval.fault_injection`
  with 11 documented injection types and expected recovery descriptions,
  evaluator JSONL metadata recording, deterministic request triggers,
  action proxies for temporary `DetectObjects` failure, corrupted `PlanTask`
  responses preserving outer success claims, stale/obstacle-mutated
  `GetSceneGraph` responses, plan/scene corruption helpers, and a client for the
  new eval_mode-only `/sim_eval/inject_fault` simulator service
  (`displace_object`, `set_object_velocity`, `open_gripper`). Simulator hooks are
  exposed only when `sim_node` starts with `eval_mode=true`; autonomous packages
  never import the evaluator or call `/sim_eval/*`.
- **Validation and documentation:** added deterministic core/recovery/
  verification/budget/cancellation tests, fault-injection metadata tests,
  static boundary tests, mock-ROS integration tests, and resumable bounded live
  qualification runner `scripts/validation/executive_qualification.py` with
  preserved attempts and resource sampling; updated README, architecture,
  interfaces, setup, testing, benchmarks, roadmap, troubleshooting and
  changelog.

#### Validated

- **Final local verification change set:** `ruff check .`/`ruff format --check .`
  PASS (271 files); **430 unit passed** (71 deselected, 46.09 s); **43
  architecture passed** (12.46 s); **16 non-render simulation/controlled skills
  passed** (55.61 s); **8 render passed** (24.18 s); **45 non-render
  non-model integration passed** together (249.81 s) including 6 executive
  mock-ROS tests; full `colcon build --symlink-install` **10 packages** (70 s);
  `colcon test`/`test-result --verbose` **22 tests, 0 errors/failures/skipped**
  (44.7 s). The first integration run exposed and fixed a missing node spin in
  `SimFaultInjectionClient.call` (now matches `GroundTruthClient` optional spin
  behavior) and a host-pause diagnostics timeout; both passed on isolated and
  clean full-suite reruns. A CI run then exposed intermittent Fast DDS
  goal-response timeouts caused by repeated `rclpy.init()`/`shutdown()` cycles
  across executive/planning harnesses; harness teardown now preserves one shared
  `rclpy` context per pytest process while still destroying nodes, servers and
  subprocesses. The combined reproducer (12 tests) and final full 45-test
  integration rerun passed (249.81 s) without weakened assertions. Real
  perception-model tests were not rerun (inference path unchanged; historical clean 2 passed).
- **Bounded genuine executive qualification (real local `qwen2.5:1.5b-instruct`,
  digest verified, development seeds only, CPU-only):** **13/13 current cases
  PASS** (2 nominal real-model `SUCCESS` + 11 evaluation-only fault scenarios,
  0 failed/not run), with 43 attempt snapshots preserved including 30
  superseded/failed earlier attempts and fixed harness defects. Nominal seed
  1012 pick/place container `SUCCESS` in 363.4 s (2/2 steps, zero recoveries,
  fresh observation scene v2 independently verified `inside`); nominal seed
  1049 relative `left_of` placement `SUCCESS` in 418.5 s (2/2 steps, fresh
  scene v2 `left_of` verified; execution 0 stopped safely `ESTOPPED` on a
  pre-completion host-pause latch with zero skill dispatches and was recovered
  only by the disclosed bounded operator reset; execution 1 completed cleanly).
  All 11 fault scenarios passed their scenario criteria with evaluator JSONL
  injection metadata: corrupted plan rejected before skill execution then valid
  re-plan success; temporary perception failure recovered through bounded
  observation retry; stale scene rejected `SCENE_NOT_USABLE` before motion with
  inventory refresh recovery; occluded and unreachable targets ended explicit
  safe `PERCEPTION_NEEDED`/`INFEASIBLE` with zero skill dispatch; schema-valid
  synthetic obstacle drove `NO_GRASP_FEASIBLE` with ordered refresh →
  alternative-grasp → symbolic-replan recovery; plan-response target
  displacement caused `GRASP_NO_CONTACT` and bounded terminal failure;
  plan-response container displacement caused `SCENE_CHANGED` with
  inventory/targeted refresh and independently rejected symbolic replan;
  controlled lift gripper opening caused genuine measured width slip
  (`0.0456 m`) with bounded refresh/replan and successful re-grasp before safe
  terminal failure; physical displacement into world-space `panda_link5`
  produced genuine `robot_object_contact` safety degradation and immediate
  `SAFETY_NOT_NOMINAL` stop with `estop_auto_cleared=false`; active-skill
  cancellation returned `CANCELLED` with 0.0432 s ack, 5.7041 s request-to-
  result, 2 late results discarded and 0.0 rad/s post-cancel joint velocity.
  Fault-case wall times were 106.1–236.4 s; minimum system available memory
  was 3,139 MiB, peak load1 15.26, CPU thermal telemetry unavailable in WSL2;
  committed config hashes and disclosed harness overrides are recorded in each
  case JSON under gitignored `artifacts/executive/qualification/`. Frozen
  full-family manipulation cohort, randomized/repeated populations and all
  full-system benchmark profiles/ablations remain **NOT RUN**; held-out seeds
  9001–9100 remain untouched.

#### Known limitations

- Recovery is deterministic and bounded; it does not guarantee recovery from
  arbitrary failures or unreachable/unsafe scenes, and safe termination stops
  without motion when required safety/freshness/budget/authorization gates fail.
- `py_trees_ros` is unavailable; the ROS bridge is a thin custom non-blocking
  `rclpy` adapter. CPU-only perception and local LLM latency dominate instruction
  wall time. Bounded live qualification is not a full randomized population or
  full-system benchmark; full live manipulation-family validation and integrated
  benchmarking remain outstanding, and held-out benchmark seeds are untouched.
- Closed-loop verification depends on fresh perception observations; disabling
  it yields an explicitly unverified diagnostic result. Fault-injection
  scenarios exercise evaluation-only transport boundaries and simulated
  physical faults, not hardware faults. Simulation safety is not hardware
  certification.

#### Pre-release — Local LLM symbolic planning and deterministic validation

#### Added

- **Implemented `embodied_task_planning`:** ROS-independent planning core and
  thin `task_planner_node` exposing `/planner/plan_task` (`PlanTask`) in
  `PLAN`, `REPAIR`, and `EXTRACT_QUERIES` modes. Added deterministic
  instruction/reference analysis and scene grounding for supported symbolic
  patterns (category/color/size, spatial relations, quantifiers/exceptions,
  protected objects, obstruction targets, containers, marked regions, relative
  placement, support stacks, size-ordered stack/arrange sequences, preservation
  constraints), authoritative pre-generation guards for ambiguity/clarification,
  targeted perception queries, missing/uncertain observations, contradictory
  constraints, impossible geometry, unsafe/unsupported requests, and holding
  preconditions, plus bounded grounded scene/context views.
- **Strict schemas and local model control:** Pydantic v2 models with
  `extra="forbid"`, discriminated skill/destination/constraint unions, strict
  finite pose validation, request-specific JSON-schema filtering over catalog
  skills/destinations (removing raw poses/`reach`/`table_pose` from the LLM
  schema), and schema-constrained local Ollama generation (`think:false`,
  deterministic temperature/seed, bounded context/output/timeout/retries,
  loopback-only endpoint enforcement, model digest verification, cancellable
  socket-abort requests discarding late output, and explicit model unload).
- **Deterministic symbolic validation and bounded repair:** independent
  symbolic-state simulator checks gripper/holding preconditions, placement/
  container/region/support/relative geometry, stacking/order/overlap, protected
  objects, goals/constraints, and reach/capacity constraints; invalid output is
  never accepted, raw attempts/errors are preserved, and up to two bounded
  repairs use compact exact-grounded requirements and schema-valid step
  patterns. Invalid/unsafe/code/shell/non-catalog/unknown-ID/raw-pose model
  content is deterministically rejected.
- **ROS integration:** `task_planner_node` worker-thread inference with
  progress/status feedback, `/scene/graph` subscription and `GetSceneGraph`
  fetch, scene freshness/version/reset/reference checks, single-active-request
  `BUSY` handling, real cancellation and request deadlines, `SCENE_CHANGED`
  rejection of late results when the scene changes during inference, and
  non-executable structured result fields (outcome, validated plan JSON only
  for `PLAN`, queries/clarification/validation reports, model/timing/trace
  metadata). Extended `PlanTask.action`; added `planning.launch.py`,
  `config/planning.yaml`, config validation, console entry point, and package
  metadata.
- **Independent evaluation and validation tooling:** independent
  `embodied_eval.planning_metrics` outcome/goal/constraint/safety metrics;
  `scripts/validation/planning_validation.py` frozen calibration/final manifest,
  resumable per-case runner, preserved attempts/raw outputs/resource sampling
  and summaries; `scripts/validation/planning_ros_validation.py` real-model ROS
  action validation; `scripts/generate_planning_demos.py` evaluation figure;
  unit/evaluator/architecture-boundary and mock ROS integration tests.
- **Documentation:** updated README, architecture/interfaces/setup/testing/
  benchmarks/roadmap/troubleshooting/changelog and media documentation with
  feature-based descriptions and measured results.

#### Validated

- Calibration (8 cases, separate split) passed 8/8 outcomes for both `qwen2.5:1.5b-instruct` and `qwen3:1.7b` (6/6 feasible each). Frozen 46-case/20-family development manifest `cabcfefe…` (`qwen2.5:1.5b-instruct` selected default): **43/46 (93.5%)** outcomes correct, feasible plans 25/28, first-attempt semantic valid 28.6%, post-repair semantic valid 89.3%, wall mean 31.3 s, peak Ollama RSS 2537 MiB; comparison `qwen3:1.7b` achieved 46/46 (100.0%) outcomes, feasible plans 28/28, wall mean 37.5 s, peak RSS 6138 MiB. Failed cases/attempts and `qwen3:4b` calibration evidence are preserved under `artifacts/task_planning/`; no invalid plan was accepted.
- `task_planner_node` real-model ROS validation (local Ollama): schema-
  constrained plan success with feedback/result validation; concurrent `BUSY`
  rejection; `SCENE_CHANGED` rejection of a late real-model result when the
  published scene changes; pre-generation stale-version/freshness `STALE_SCENE`
  rejection; real-model cancellation and timeout late-response discarding with
  node responsiveness; deterministic unsafe-instruction and ambiguity guards;
  unavailable-server (`OLLAMA_UNAVAILABLE`) and missing-model
  (`MODEL_UNAVAILABLE`) errors; runtime ROS graph audit with no
  motion/skill/actuator/privileged interfaces.
- Architecture boundary tests verify `embodied_task_planning` has no
  privileged/evaluator imports or references, the core is ROS-independent
  outside the thin node, the node has no execution/motion clients, and the
  package has no shell/dynamic-code execution paths. GUI/CUDA/cloud APIs are not
  used; selected/comparison models run locally on CPU with one model resident
  at a time.

#### Known limitations

- Deterministic instruction parsing covers supported symbolic patterns and
  rejects unsupported/unsafe requests; it is not an open-ended natural-language
  parser. Compact CPU models are schema-constrained and can require bounded
  repair; generation latency is tens of seconds on CPU. `qwen3:4b` calibration
  showed prohibitive latency/resource pressure and was not evaluated on the
  frozen set.
- Cancellation aborts the client socket and discards late responses; Ollama may
  still finish aborted CPU generation internally. The planner node emits
  symbolic plans only and does not sequence/execute skills; no executive or
  live perception→planning ROS loop is implemented. Frozen evaluation is a
  46-case/20-family development component validation (28 model-planned + 18
  deterministic-guard cases) with two compact models, separate calibration
  tuning, synthetic/recorded scene graphs, and preserved earlier attempts; it is
  not full-system held-out benchmark evaluation, and all benchmark profiles
  remain **NOT RUN**.
- Full live-perception manipulation-family validation remains outstanding and
  was not executed by this change set; existing manipulation-skill/live pilot
  and bounded runtime-qualification evidence are unchanged.

#### Pre-release — Autonomous geometric manipulation skills

#### Added

- **CPU-only runtime reliability improvements:** dedicated lightweight
  single-threaded I/O nodes/executors handle high-rate state subscriptions in
  scene, perception, and motion nodes (avoiding rclpy `MultiThreadedExecutor`
  dispatch/busy-spin overhead), ROS spin loops run as background
  `executor.spin()` calls with ordered timeout-bounded shutdown, and the
  independent safety monitor enforces monotonic message/reset ordering.
  Scheduling gaps are diagnostic only and never discount wall stream-age or
  sustained-fault timers or refresh stale data; duplicate/out-of-order joint
  stamps are ignored for liveness, older safety/diagnostics stamps cannot
  overwrite newer state, and decreasing reset counters are ignored. Monitor
  latch clearing requires a strict post-latch explicit reset-counter increase
  with generation consistency while the simulator reports `NOMINAL`.
  `TriggerEstop` supports optional guarded reset-counter fields so delayed
  e-stop requests cannot invalidate newer reset/state, and
  `TrajectoryExecutor` requires fresh `NOMINAL` safety status before and during
  execution (`STATE_STALE` otherwise). Configured safety thresholds are
  unchanged; genuine stale streams still fault, and immediate limit/velocity/
  contact faults are unaffected. On hosts with at least eight CPUs, simulator
  physics/state threads and the independent monitor share a dedicated logical
  safety CPU while renderer/llvmpipe threads use the remaining CPUs. Duplicate
  launch SIGINT delivery during cleanup is ignored safely, shutdown paths are
  ordered and bounded, and per-CPU scheduling-gap diagnostics and regression
  tests were added.
- **Frozen live-family validation tooling and independent physical evaluator:**
  `skills_live_family_manifest.py` defines an 80-episode development-seed
  validation manifest (30 container pick/place — 16 cubes and 14 cylinders
  selected to fit the existing conservative container-release clearance policy —
  10 relative `left_of`, 10 two-block stacks, 10 three-block stacks, 10
  marked-region pushes, and 10 genuine low-effort slip experiments) disjoint
  from calibration seeds, pilot cases, and held-out seeds, with deterministic
  canonical hashing, config/runtime/script software fingerprints, and explicit
  archive-on-refreeze history. `skills_live_family_runner.py` is a resumable
  bounded runner with fresh stack per episode, perception-only scene selection,
  placeholder substitution into catalog skill requests, independent
  evaluator-only ground-truth client and trace sampling, targeted
  post-manipulation observation with transient retries and strict gating,
  per-episode attempt/case/summary accounting (first-attempt vs. retry vs. final
  status), and manifest/software mismatch requalification.
  `embodied_eval.manipulation_metrics` adds independent physical pass/fail
  checks from evaluation-only snapshots: lift/transport and container
  interior/floor/settling/neighbor displacement; footprint-separated `left_of`
  relation; stack support gap, footprint overlap, upright tilt, order, and
  settling; push displacement/containment/lateral deviation; and physical
  non-lift vs. reported `GRASP_SLIP`. `GetGroundTruth` now supplies category/
  color, per-object static/geometry/velocity metadata, and target-region
  geometry in both masked and unmasked evaluation paths.
- **Bounded runtime qualification tooling:** `skills_live_stream_monitor.py`
  measures live `/joint_states`, `/clock`, dynamic/static `/tf`, camera frame,
  safety/monitor transition, scheduling-gap, and control-jitter metrics in a
  separate process; `skills_runtime_qualification.py` provides resource
  preflight with thermal-telemetry status, bounded nominal episode
  qualification with per-process CPU/RSS sampling and rendering-diagnostics
  capture, and focused live cancellation, deliberate e-stop/explicit-reset,
  and genuine stale-state monitor-fault tests.
- **Bounded runtime-qualification result:** the one nominal privileged live
  episode (seed 1009, real pinned models, fresh stack, evaluator-only physical
  checks) succeeded in 516.31 s: `pick`/`place` both `SUCCESS`, targeted
  post-observation `SUCCESS`, all independent physical checks true (lift
  0.1622 m, transport 0.1958 m, floor contact, settling, no neighbor motion),
  final `NOMINAL`, zero rendering failures/contact faults, runtime boundary
  clean before/after; one pre-manipulation startup host-pause stale latch was
  recovered only by explicit reset (0.377 s). Focused live cancellation,
  deliberate e-stop/explicit-reset, and genuine stale-stream monitor fault
  tests all passed; stream/monitor/CPU/RSS/render metrics are recorded under
  `artifacts/manipulation_skills/reliability_audit/qualification/` and in
  `docs/TESTING.md`. The frozen 80-episode full-family manifest
  (`a306bdac0d08fdebb79133daf2a5497a68ae17c20101850bbd4076836e901c80`)
  has not been executed; full live family validation remains outstanding.
- **Validation scope clarification:** the controlled physical fixture (76/80)
  is disclosed non-autonomous evidence only, and the perception-driven live ROS
  evidence is a five-case pilot (5/5 cases); full live-perception family
  validation (>=30 container pick/place episodes covering cubes and cylinders,
  >=10 relative placement, >=10 two-block stacks, >=10 three-block stacks,
  >=10 marked-region pushes, and genuine physical slip detection) remains
  outstanding and is not claimed as completed.
- **`embodied_skills` manipulation-skill package:** ROS-independent deterministic
  grasp synthesis (top-down/square/axis/cylinder/sphere/elongated and side
  candidates with collision/IK filtering, scoring and deterministic validation),
  geometric placement planning (containers, marked regions, support surfaces,
  two/three-block stacks, relative-object relations with bounded free-axis
  offsets and symmetry-aware orientation selection), holding-state tracking
  (`EMPTY`/`CANDIDATE`/`PROVISIONALLY_HELD`/`VERIFIED_HELD`/`UNCERTAIN`/
  `RELEASED`/`LOST`) with measured-width/slip monitoring, isolated carried-object
  attachment, stale/reset/scene-version rejection, targeted refresh with
  relocation hints, safe post-release retreat, wrist-free push planning, and
  motion/gripper verification. Catalog: `reach`, `grasp`, `pick`, `place`,
  `push`, `stack`, `release`, `retreat`, `move_to_perception_pose`, `move_home`.
- **Thin ROS 2 skill server and configuration:** `/skills/execute`
  (`ExecuteSkill` action) with catalog-only requests, schema/parameter
  validation, one active skill at a time (`BUSY`), cancellation, timeouts,
  e-stop handling, typed outcomes (including `SUCCESS`, `NO_GRASP_FEASIBLE`,
  `GRASP_NO_CONTACT`, `GRASP_SLIP`, `MOTION_PLAN_FAILED`, `UNREACHABLE`,
  `COLLISION_EVENT`, `OBJECT_NOT_FOUND`, `OBJECT_MOVED`, `STALE_SCENE`,
  `PLACE_UNSTABLE`, `TIMEOUT`, `CANCELLED`, `ESTOPPED`), holding/effects JSON,
  stage timings, optional JSONL traces, and shared lightweight state
  subscriptions. Deterministic `scripts/export_skill_catalog.py` exports
  `config/skill_catalog.yaml` from `config/skills.yaml`; `scripts/demo_skills.py`
  provides controlled and full-ROS developer harnesses; `skills.launch.py`
  starts the complete stack with `eval_mode=false`.
- **Scene support for skills:** validated targeted `UpdateScene` mode/queries,
  manipulation relocation hints with identity-preserving tracker reservation,
  deterministic manipulation-eligibility assessment and point-cloud samples on
  scene nodes, object point-cloud export, and strict semantic/unknown-depth role
  separation so depth-only unknown clusters never overwrite perceived semantic
  geometry or stored container interiors.
- **Motion/safety extensions:** narrow allowed-contact policies for intended
  carried-object support/table contact and gripper links (including post-release
  support-adjacent retreat scoped to narrow gripper links), support-plane-aware
  elevated scene geometry, midpoint-sampled footprint overlap, and geometric
  on-top support relations for explicitly carried-over support verification,
  planning-scene/checker
  support for carried-contact metadata, MuJoCo `noslip_iterations="2"` to remove
  artificial soft-contact slip creep for stable grasps, contact-fault body-pair
  and normal-force diagnostics, push tool retreat clearance for fresh
  observation, thread-safe bounded TF history with fresh-observation capture
  checks and retries to avoid stale buffered observations after long CPU-only
  inference, bounded CPU/worker thread use, dedicated queued dynamic-TF
  publication off the physics thread, buffered reliable QoS histories for
  clock/safety/diagnostics/TF so transiently busy subscribers cannot
  backpressure the physics loop, conservative 25% command timing dilation in
  the ROS trajectory executor (geometric path and tracking limits unchanged),
  and role-safe scene tracking preservation.
- **Validation tooling and tests:** disclosed controlled physical fixture
  (`scripts/validation/skills_physics_fixture.py`), frozen controlled-family
  runner (`scripts/validation/skills_validation.py`), fresh live
  perception-driven ROS pilot (`scripts/validation/skills_live_validation.py`)
  with runtime privileged-interface audits and operator safety-recovery logs,
  deterministic skill core unit tests, simulated contact-physics tests, ROS
  integration tests, and static/runtime privileged-boundary checks.

#### Validated (controlled physical fixture, disclosed non-autonomous)

- Frozen controlled validation manifest `dea242e51656fbde23a93a4ff9468b0e6225577d6407869d29c790b838449812`:
  **76/80 succeeded (95.0%)**, all family thresholds met — pick/place container
  29/30 (96.7% ≥80%), relative placement 10/10 (100% ≥80%), two-block stack
  10/10 (100% ≥80%), three-block stack 10/10 (100% ≥80%), marked-region push
  8/10 (80% ≥80%), low-effort slip stress 9/10 (90% ≥90%). All 80 episodes
  ended `NOMINAL` with zero safety faults; failed episodes preserved with typed
  outcomes (`NO_GRASP_FEASIBLE` for blocked short cube seed 1003 in pick/place
  and slip stress, one `PUSH_UNSATISFIED`, one push `MOTION_PLAN_FAILED`).
  Earlier probe/pre-fix runs and attempts are preserved; no safety thresholds
  were relaxed.
- Fresh perception-driven live ROS pilot (real pinned local Grounding DINO
  Tiny + SAM 2.1 Hiera Tiny models, `eval_mode=false`, runtime
  privileged-interface audit; frozen manifest
  `06fbeeca9bd77af8f9280641e45e106b6f8ce2ba4092ed2f6169b013cfc26358`):
  **5/5 cases succeeded** and **9/9 executed skills returned `SUCCESS`** —
  cube pick/place into container, cylinder pick/place into marked region,
  relative `left_of` placement, two-block stack, and marked-region push — with
  final safety `NOMINAL`, zero contact faults, no `/sim_eval` service/topic
  before or after, mean case wall 285.44 s, and peak process-tree RSS
  4592.69 MiB. Four host-contention safety-reset recoveries (0.41–0.45 s) and
  all preserved attempts are recorded: 80 attempt JSON files total (12 under
  the final manifest including 7 `ESTOPPED` failures retried with fresh
  stacks) plus 17 superseded case/manifest snapshots; no safety thresholds
  were relaxed.
- Controlled harness demos for `pick_place_container` and `motion_skills`
  passed; catalog export/check and unit/architecture/physics/ROS integration
  tests cover grasp/placement/holding/scene-session logic, physical contact,
  skill-server behavior, and privileged-boundary separation.

#### Pre-release — RGB-D 3D scene understanding and spatial reasoning

#### Added

- **`embodied_scene` calibrated RGB-D pipeline:** direct NumPy back-projection
  from synchronized RGB-D/CameraInfo (`32FC1` metric depth aligned with RGB,
  optical-frame convention), mask-eroded instance point-cloud extraction with
  depth-discontinuity/flying-pixel rejection, radial outlier filtering, bounded
  voxel downsampling, and 3D connected-component clustering. Deterministic
  depth-derived table/support plane estimation with RANSAC, static table prior
  consistency checks, and structured plane failure statuses (no silent prior
  substitution unless configured).
- **Object localization, geometry, and semantic consistency:** single-view
  geometry for boxes/blocks/containers/trays/cups/cylinders/spheres/capsules/
  irregular objects, support-z alignment, hollow-interior bottom/wall/rim
  estimation, explicit position/dimension uncertainty, quality and
  partial-observation flags, symmetry-aware yaw observability, cross-label
  duplicate merging with nested container/object preservation, geometric
  consistency rejection of implausible detections, and depth-derived unlabeled
  `unknown_obstacle` discovery with robot exclusion from timestamp-correct link
  TF poses and conservative occlusion/uncertainty padding.
- **Persistent tracking and scene graph:** lightweight timestamp-aware 3D
  multi-object tracker with Hungarian association, label/color/dimension gates,
  monotonic persistent IDs, `TENTATIVE`/`CONFIRMED`/`OCCLUDED`/`LOST`/`STALE`
  lifecycle, duplicate merging, reset-generation invalidation without ID reuse,
  out-of-order rejection, uncertainty growth, and damped visibility shifts;
  Pydantic schema-validated scene graph (`SceneGraphModel`) with finite-pose/
  relation-endpoint validation, compact planner/LLM view, warnings,
  abstentions, and known limitations.
- **Deterministic D9 spatial reasoning:** robot-base-frame (`panda_link0`, +x
  forward/away, +y left, +z up; in front of = closer to robot) `left_of`/
  `right_of`, `in_front_of`/`behind`, `near`, `inside`, `on_top_of`,
  `supported_by`, `larger_than`/`smaller_than`, and `obstructing` relations with
  separation/deadbands, evidence JSON, confidence, and asserted/uncertain/unknown
  status; unknown obstacles participate in obstruction checks.
- **Collision-scene conversion:** scene graphs convert to motion
  `CollisionObject` payloads with explicit geometry source/uncertainty/padding,
  hollow container decomposition into bottom + four walls (cup bottom cylinder
  + 12 wall boxes), conservative OBBs for unknown obstacles, and rejection of
  stale/reset/version-mismatched graphs; offline artifact-replay payloads are
  labeled `offline_artifact_replay` and rejected by `/motion/update_planning_scene`
  as authoritative live planning scenes.
- **ROS 2 scene integration:** `scene_node` with `/scene/update` (`UpdateScene`),
  `/scene/graph`, `/scene/get_graph` (`GetSceneGraph`), `/scene/markers`
  (`MarkerArray` boxes/labels/relation lines), and `/scene/diagnostics`; exact
  observation-id perception requests, timestamp-correct TF/joint context,
  single-active update, cancellation/timeout, reset invalidation, post-inference
  `CURRENT`/`STABLE_AGED` planning freshness policy, and no privileged services
  in `eval_mode=false`. Extended `ObjectNode.msg`, `SpatialRelation.msg`,
  `SceneGraph.msg`, `GetSceneGraph.srv`, and `UpdateScene.action` with structured
  graph/collision/planner-view outputs; added `scene.launch.py` and
  `config/scene.yaml` validation.
- **Independent evaluator metrics and validation tooling:** `embodied_eval`
  scene localization/geometry/relation/unknown-obstacle metrics derived from
  privileged ground truth only in evaluator code; frozen calibration/final
  manifests and config hashes; resumable offline recorded-observation runner
  with provenance verification against settled simulator state; resumable live
  ROS scene→motion runner with bounded batches, attempt preservation, safety
  recovery recording, and resource telemetry; deterministic synthetic tracking
  fixtures; isolated offline perception-derived planning study; public
  demonstration generator; static/runtime scene privileged-boundary checks.

#### Validated

- **Calibration (3 compatible genuine observations):** 3/3 scenes, 8/8
  visible GT matched, XY median 4.00 mm (target ≤10 mm), mean 3.21 mm, p95
  5.08 mm, max 5.12 mm; height error median 0.017 mm; support accuracy 100%.
- **Final 40-scene offline evaluation (frozen development seeds, independent
  evaluator GT, provenance-verified recorded RGB-D):** 40/40 scenes success;
  219/238 visible physical GT matched (92.0%; visible recall 94.8%, partial
  69.2%); XY error mean 3.51 mm, median **4.04 mm**, p95 6.48 mm, max 31.82 mm
  (three >20 mm outliers investigated: capsule mislabeled as cylinder, narrow
  merged/partially occluded cube footprints); height error median 0.030 mm;
  long/short dimension error median 4.69/6.00 mm; footprint IoU mean 0.796;
  87 yaw-observable median 1.25e-6 rad, p95 0.204 rad; spatial conditional
  accuracy 97.23% (3726/3832), precision 96.53%, 0 contradictory relations;
  20 unknown obstacle nodes, 0 false unknown, 19/19 unmatched visible GT
  covered (XY median 2.99 mm), 10/10 obstacle-category GT collision-covered;
  downstream pipeline mean 0.887 s (median 0.744, p95 1.553), process RSS mean
  755 MiB (max 782 MiB).
- **Live ROS validation (20 fresh development scenes, real pinned models,
  `eval_mode=false`, bounded batches):** 20/20 perception → scene graph →
  planning-scene update → OMPL RRT-Connect → `FollowJointTrajectory`
  executions successful with zero unintended contacts, `NOMINAL` safety,
  20/20 stale-version and post-update obsolete-plan `SCENE_CHANGED` rejections,
  and runtime absence of privileged interfaces; all `STABLE_AGED` planning-
  usable with warnings; scene update wall mean 94.24 s (median 84.73, p95
  161.02, max 195.30), downstream mean 5.32 s, planning mean 5.12 s, execution
  mean 0.788 s; min sampled clearance 23.1 mm; process-tree peak RSS 4103.95
  MiB. Independent monitor wall-stale e-stops under host CPU contention caused
  11 explicit reset recoveries across 9/20 cases (all recorded); 27 attempt
  files including 6 earlier failed attempts were preserved.
- **Tracking and planning studies:** synthetic 10/10 scenarios passed (0
  duplicates/ID switches, occlusion/reappearance, reset new ID, lifecycle,
  out-of-order rejection, damped surface shift); genuine live 3-update
  sequence succeeded with persistent ID stability 1.0, 0 duplicate tracks,
  ≤0.026 mm drift and 13.4 ms in-flight e-stop check; offline perceived-scene
  motion study showed direct `INVALID_PATH` vs RRT-Connect success for semantic
  container decomposition (seed 1011) and unknown obstacles (seed 1018), and
  rejected stale/replay/version-mismatched inputs.
- **Tests and media:** 30 scene-focused tests (25 unit/evaluator + 5
  architecture), total suites 299 unit, 28 architecture, 12 non-render sim, 29
  non-render integration, 8 render, 2 real-model tests; Ruff clean; 10-package
  colcon build and 22 colcon tests passed; five genuine scene figures 63–315
  KB generated from saved evidence.

#### Known limitations

- Single-view RGB-D cannot observe fully occluded objects or prove free space
  behind visible surfaces; back faces and dimensions are approximate and carry
  explicit uncertainty; yaw is unobservable for rotationally symmetric objects
  and modulo symmetry for cubes/boxes.
- CPU-only perception inference takes tens of seconds per update; the scene
  node labels unchanged-generation graphs as `STABLE_AGED` with warnings rather
  than pretending they are `CURRENT`. On a heavily loaded CPU-only host, model
  inference can starve wall-clock ROS streams enough that the independent safety
  monitor latches an e-stop; validation records every trip and performs an
  explicit safety reset before motion.
- Semantic misses can appear as depth-derived unknown obstacles; those are
  conservatively padded and unlabeled. Visually identical exchanged objects
  cannot be reliably re-identified from single-view association; hidden
  geometry/occlusion is not recovered.
- Scene-understanding validation uses frozen development seeds and recorded or
  live development observations; held-out benchmark seeds 9001–9100 remain
  untouched and full-system benchmark results remain **NOT RUN**.

#### Pre-release — Open-vocabulary visual perception

#### Added

- **`embodied_perception` runtime:** event-driven `/perception/detect`
  (`DetectObjects`) action node with `INVENTORY`/`TARGETED` modes, optional exact
  `observation_id`, per-request timeout/profile/debug-image flags, structured
  failure codes, model revisions, stage timings, ambiguity metadata, and
  schema-validated detection payloads; on-demand `/perception/debug_image`
  overlay rendered from genuine source observations and predictions.
- **Pinned local models and isolated inference worker:** Grounding DINO Tiny
  (`a2bb814dd30d776dcf7e30523b00659f4f141c71`) and SAM 2.1 Hiera Tiny
  (`de431c4043854a71d8101e17995dfe596bf101a5`) loaded only from verified local
  snapshots (`local_files_only=true`, `trust_remote_code=false`); dedicated
  spawned worker process with lazy loading, model reuse, bounded single-request
  queue (`PERCEPTION_BUSY`), cooperative cancellation plus bounded terminate/
  restart grace, timeout late-result discard/termination, startup/crash
  structured failures, worker restart, and resource-profile validation
  (`cpu_only` verified; GPU profiles rejected as unverified). No training,
  fine-tuning, imitation learning, or cloud APIs.
- **Observation and query pipeline:** bounded synchronized RGB-D/CameraInfo/
  clock/diagnostics observation buffer with exact `obs-g<generation>-t<stamp_ns>`
  IDs, freshness/reset-generation checks, stale/reset invalidation, latest-
  eligible selection; query normalization/canonical phrases/synonyms/color
  terms/token and 128-query limits; curated generic inventory prompt batches
  (main, cylinder, marked region); batched Grounding DINO inference; unsupported
  phrases produce no invented objects.
- **Postprocessing and outputs:** category box thresholds, area/aspect/border
  filters, synonym-aware box/mask suppression with nested container/object
  preservation, targeted color-mismatch filtering, mask quality/inside-box/area
  checks, row-major background-first RLE masks, deterministic ambiguity metadata,
  mask-restricted color classification (RGB/HSV/Lab, mixed/achromatic
  black/white/gray handling, confidence/unknown/ambiguous diagnostics), and an
  explicitly labeled classical HSV marked-region backend.
- **Interfaces and evaluator boundary:** extended `ObjectDetection.msg`,
  `DetectObjects.action`, and `GetGroundTruth.srv`; eval-mode-only exact
  snapshot cache and instance-mask/visibility rendering in `sim_node` and the
  privileged provider; `embodied_eval.perception_metrics` independent matching/
  aggregation and mask-capable ground-truth client; perception static boundary
  checks and runtime no-privileged-interface tests.
- **Bringup and validation tooling:** `perception.launch.py`; `config/
  perception.yaml` and updated resource profiles; frozen calibration/final
  manifests and config hash; resumable ROS/ROS-free validation runners;
  equivalence check; predefined targeted-query validation; concurrent motion/
  cancellation/e-stop/monitor/stale/timeout/reset safety validation;
  `scripts/generate_perception_demos.py` and public media
  `open_vocabulary_detection.png`, `instance_segmentation.png`,
  `tabletop_color_classification.png`, `targeted_object_queries.png`, and
  `perception_evaluation.png`.
- **Simulation/safety robustness improvements discovered during integration:**
  same-scenario/seed resets reuse the compiled model and restore state directly;
  `sim_node` advertises reset-in-progress diagnostics so the independent monitor
  grants bounded reset grace during cross-scenario model rebuilds; arm e-stop/
  cancellation hold captures the hold target once so outer feedback holds the
  measured position instead of drifting; perception debug image publisher uses
  reliable QoS.

#### Validated

- **Final 40-scene ROS perception evaluation (frozen development seeds,
  independent evaluator masks, all 40 SUCCESS):** core recall@IoU0.5 block
  family 98.6%, cube 100%, rectangular block 94.4%, cylinder 88.6%, container
  97.5%; overall detection 222 TP / 187 FP / 42 FN, precision 54.3%, recall
  84.1%, F1 0.660; matched mask IoU mean 0.970 (median 0.984, p95 0.994);
  end-to-end mask coverage@0.5 83.3%; color conditional accuracy 97.3%,
  object+color end-to-end 81.8%; 0 final duplicates (raw duplicate rate 12.4%,
  0 false suppressions); nested retention 9/11; visible recall 88.3%, partial
  occlusion recall 54.5%; action wall mean 55.70 s (median 50.06, p95 86.24,
  max 119.71); detector mean 42.68 s; segmenter mean 7.04 s; worker ~2.0 GiB
  RSS. Honest weak categories: irregular_composite 0/8, obstacle 0/10, orange
  43.8%, elongated_fruit 75.0%, marked_region 80.8%.
- **Targeted validation:** 6/6 predefined requests completed `SUCCESS`,
  including novel/absent/unsupported phrases, targeted color/shape queries,
  ambiguous queries, and an 84-query long batch processed in 3 model batches;
  misses, incorrect matches, and ambiguity errors are preserved in evidence.
- **Safety/concurrency:** all 12 checks passed (motion execution `3.01 s`/
  cancellation `0.033 s` during inference; e-stop during inference with service
  response `0.023 s` and abort result `0.024 s`; independent synthetic-monitor
  injection → simulator `ESTOP` `0.104 s` with 0 false positives; stale/missing
  rejection `0.047 s`; cancellation ROS ack `0.041 s` and bounded worker
  termination `1.58 s`; timeout late-result discard/termination `3.02 s`; reset
  invalidation `RESET_INVALIDATED`; 72 camera frames; responsive clock/joint
  callbacks max gap `0.083 s`; debug image matches source; peak process RSS
  `3290 MiB` with worker restarts). Final rerun ran under elevated external
  host load (first inference wall `227.9 s`) with bounded timeouts.
- **Equivalence:** ROS action vs ROS-free pipeline on identical saved RGB
  observation: 7/7 detections matched, max confidence difference `1.9e-8`,
  minimum mask IoU `1.0`, 7/7 color/source agreement.
- **Tests:** 269 unit, 23 architecture, 12 non-render sim, 8 render, 21
  non-model integration non-render in one run plus opt-in real-model ROS test
  passed separately (2/2 model tests including real pipeline), 10-package colcon
  build, 22 colcon tests with 0 failures/errors.

#### Known limitations

- CPU-only inference is slow (tens of seconds per scene; action wall mean
  55.7 s, max 119.7 s) and worker memory is ~2 GiB; GPU profiles unverified.
- Detection precision remains modest (54.3%); irregular composite/static
  obstacle categories were not recalled, orange and partially occluded objects
  are weaker, and masks are 2D box-prompted outputs; 3D geometry is estimated
  separately from calibrated depth with explicit uncertainty.
- Best-effort RGB-D topics occasionally require evaluator observation-capture
  retries (10/40 final scenes used 1–3 retries; 12 earlier runner attempts are
  preserved as failures under `artifacts/perception/final/ros/attempts/`).
- CPU thermal telemetry is unavailable in WSL2; bounded batches were run with
  external host monitoring; simulation safety is not hardware certification.
- At this milestone, scene understanding, manipulation skills, local LLM
  planning, behavior-tree executive, and full-system benchmark runner were not
  yet implemented; RGB-D scene understanding is implemented in a subsequent
  release. All full-system benchmark results remain **NOT RUN**.

#### Pre-release — Kinematics, collision-aware motion planning, and safety supervision

#### Added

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

#### Validated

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
  stop-response latencies within 0.5 s budget (the stale-stream escalation
  includes the 0.5 s stale threshold plus 0.15 s sustained policy and
  evaluation/e-stop round-trip).
- **Resources:** scene construction mean `0.093 s` (median `0.049 s`), updates
  mean `0.079 s` (median `0.050 s`); 30 repeated OMPL plans 30/30 with RSS delta
  `0.0156 MiB`; peak process RSS `536.6 MiB`; CPU thermal telemetry unavailable
  in WSL2 (NOT MEASURED).
- **Regressions and tests:** Ruff clean; 188 unit, 18 architecture, 12
  non-render sim, 8 render, 17 total sim, 13 non-render integration, 16 total
  integration, 221 full root pytest; 10-package colcon build; colcon test 22
  passed; representative cube/cylinder physical-lift fixtures rerun after
  controller compatibility change both succeeded (lifts `0.1503 m` / `0.1475 m`).

#### Known limitations

- Motion validation uses explicit controlled obstacle/carry fixtures and frozen
  development seeds, not perception-derived scenes or full-system benchmarks.
  At this milestone, perception, scene graph, grasp selection, LLM planner,
  executive, and full benchmark runner were planned (perception and scene
  understanding were added in subsequent releases); all full-system benchmark
  results remain **NOT RUN**.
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

#### Pre-release — MuJoCo simulation and ROS 2 integration

#### Added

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

#### Validated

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

#### Known limitations

- At this milestone, autonomous perception, scene graph, planning, skills, LLM
  planner, executive, and benchmark runner nodes were planned (perception,
  motion planning, and scene understanding were added in subsequent releases);
  no benchmark episodes executed.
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

#### Pre-release foundation validation (2026-12-16)

Initial public foundation for the training-free language-guided robotic
manipulation framework.

#### Added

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

#### Validated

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

#### Known limitations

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
