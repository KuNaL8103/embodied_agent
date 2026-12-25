# Troubleshooting — embodied_agent

This page distinguishes **issues encountered and resolved during environment and
dependency validation** from **potential issues** for future work.

## A. Encountered issues (verified root cause + resolution)

### 1. `ensurepip` missing: standard `python3 -m venv --system-site-packages .venv` failed

- **Symptom:** venv creation message "The virtual environment was not created
  successfully because ensurepip is not available" (`apt install python3.12-venv`
  needed; no passwordless sudo).
- **Root cause:** `venv` module exists, `ensurepip` package does not on Ubuntu
  24.04 without `python3.12-venv`.
- **Resolution:** `scripts/setup_env.sh` retries with
  `python3 -m venv --system-site-packages --without-pip .venv`, then bootstraps
  pip inside `.venv` only using official `https://bootstrap.pypa.io/get-pip.py`.
  No global install and no sudo. Also implemented fallback in audit (`venv` yes,
  `ensurepip` no).

### 2. Pre-existing `$HOME/.local` packages and uv Python shadowing

- **Symptom:** `~/.local/bin/python3.12` (uv-managed) appeared before `/usr/bin`
  in PATH; fresh-shell `colcon build` selected it in CMake's Python discovery,
  then failed in `rosidl_adapter` with `ModuleNotFoundError: No module named 'em'`.
- **Root cause:** PATH order + CMake `find_package(Python3)` chose `python3.12`
  from `~/.local/bin`, which does not see apt ROS Python dependencies like `em`.
- **Resolution:** `source scripts/env.sh` activates `.venv` (whose `python3.12`
  links `/usr/bin/python3.12` and has `--system-site-packages`), so
  `colcon build` selects the project interpreter. `PYTHONNOUSERSITE=1` hides
  `~/.local` site packages. Documented build command requires sourcing `env.sh`.

### 3. `ros2 run` did not see venv-only dependency despite activated venv

- **Symptom:** `ros2 run embodied_bringup env_probe` failed with
  `ModuleNotFoundError: No module named 'pydantic'` even after `source scripts/env.sh`.
- **Root cause:** colcon/ament_python generated console script has shebang
  `#!/usr/bin/python3`, so ROS executed the system interpreter; activating `.venv`
  only changes PATH, not the script's absolute interpreter.
- **Resolution:** `scripts/env.sh` prepends `.venv/lib/python3.12/site-packages`
  to `PYTHONPATH` and sets `PYTHONNOUSERSITE=1`. The node now uses `/usr/bin/python3`
  but imports pydantic from the project `.venv`, rclpy from `/opt/ros/jazzy`, and
  NumPy 1.26.4 from apt `/usr/lib/python3/dist-packages` (no ABI conflict).
  Proven by smoke test 1 and `tests/test_ros_integration.py`. Isolated inference
  worker processes remain a fallback if dependency conflicts emerge later.

### 4. `colcon test` ran system pytest 7.4.4 against pytest>=8 config

- **Symptom:** package tests failed with `pyproject.toml: 'minversion' requires
  pytest-8.0, actual pytest-7.4.4`; interfaces test passed using 8.4.2.
- **Root cause:** system `/usr/bin/python3` for ament_python tests saw apt pytest
  7.4.4; venv pytest 8.4.2 was not on its module path.
- **Resolution:** same PYTHONPATH bridge described above; `colcon test` now uses pytest
  8.4.2 for all package tests.

### 5. Global `ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET` in shell environment

- **Symptom:** smoke test 1 failed local-discovery assertion; shell inherited
  `SUBNET` from host/container environment.
- **Root cause:** `env.sh` preserved inherited value via `${VAR:-LOCALHOST}`.
- **Resolution:** `scripts/env.sh` explicitly sets
  `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST` (override with
  `EMBODIED_ROS_DISCOVERY_RANGE`), leaving `ROS_DOMAIN_ID` untouched.

### 6. SAM 2.1 processor required TorchVision

- **Symptom:** `Sam2ImageProcessorFast requires the Torchvision library`.
- **Root cause:** Transformers' fast SAM2 image processor imports torchvision.
- **Resolution:** added pinned `torchvision==0.21.0+cpu` to
  `requirements/torch-cpu.txt` (and `0.21.0+cu124` to the optional CUDA file).

### 7. SAM 2.1 checkpoint model-type warning

- **Symptom:** Transformers warns "using a model of type sam2_video to instantiate
  a model of type sam2... may yield errors".
- **Root cause:** `facebook/sam2.1-hiera-tiny` config declares `Sam2VideoModel`
  architecture; `Sam2Model` is used for single-image box-conditioned segmentation.
- **Resolution/limitation:** the runtime perception pipeline uses the verified
  single-image `Sam2Model`/`Sam2Processor` API, records the warning in model
  metadata (`model_type_warning_observed=true`), and produced valid non-empty
  masks across the 40-scene frozen validation (0 empty-mask/segmentation
  failures). The warning is not suppressed; re-evaluate if Transformers provides
  a better-supported image wrapper API.

### 8. TOPPRA default parametrizer exceeded acceleration constraint

- **Symptom:** default `ParametrizeSpline` time-parameterization sampled
  acceleration up to ~3.5 rad/s² against a 3.0 rad/s² test limit (and increasing
  grid density did not guarantee the bound).
- **Root cause:** spline parameterization interpolation overshoot between
  constrained grid points / boundary behavior.
- **Resolution:** use official `TOPPRA(..., parametrizer="ParametrizeConstAccel")`,
  which produced max acceleration 3.000 rad/s² and velocity 1.210 rad/s within
  limits. Ruckig also passed evaluation; TOPPRA selected as the single dependency.

### 9. OMPL 2.0.3 nanobind shutdown leak diagnostics

- **Symptom:** stderr prints `nanobind: leaked ...` diagnostics on interpreter exit.
- **Root cause:** binding reference-counting behavior in official OMPL wheel.
- **Resolution/limitation:** planning functions correctly and exits code 0; documented
  as a known wheel limitation. Smoke test validates genuine planning output.

### 10. WSL2 headless rendering vs interactive viewer

- **Symptom:** `MUJOCO_GL=egl` rendering works; optional `mujoco.viewer.launch_passive`
  with GLFW timed out after 20 s under WSLg (`DISPLAY=:0`) and was terminated.
- **Root cause:** WSLg/GLFW interactive window behavior; OSMesa library absent.
- **Resolution/limitation:** headless EGL rendering with Mesa `llvmpipe` is
  validated and required; interactive viewer check is optional and reported FAIL.
  No orphan processes remain. Prefer headless rendering for automated tests.

### 11. Ollama archive lacked `zstd` CLI

- **Symptom:** official release asset is `.tar.zst`; no `zstd` binary installed;
  no sudo.
- **Resolution:** stream-decompressed with Python `zstandard` into a temporary tar
  (deleted after extraction), extracted under `$HOME/.local/opt`, symlinked
  `$HOME/.local/bin/ollama`. Server started bounded with CPU-only environment.

### 12. Ollama cold load latency on CPU

- **Observed:** first CPU inference took ~101 s (load ~84 s) in initial probe;
  smoke run recorded ~49 s wall (load ~38.8 s, 28 tokens, 8.3 s eval, 3.38 tok/s)
  for `qwen3:1.7b` Q4_K_M (~1.89 GB loaded RAM, `size_vram=0`).
- **Resolution:** kept compact 1.7B model for dependency validation; model explicitly
  unloaded after test (`keep_alive=0`), server stopped. A standalone auto-start
  rerun (server spawned/terminated by the smoke script, concurrent CPU tests)
  took 162.08 s wall with load 133.30 s and eval 13.23 s (2.116 tok/s), still
  CPU-only (`size_vram=0`). Local symbolic planning subsequently selected the
  compact `qwen2.5:1.5b-instruct` after frozen-set comparison with `qwen3:1.7b`;
  a `qwen3:4b` calibration was abandoned as unsuitable due to CPU latency and
  memory pressure (see Section 45 and [TESTING.md](TESTING.md)).

### 13. Model download bandwidth / large HF duplicates

- **Observation:** HF repos contain duplicate `pytorch_model.bin` alongside
  `model.safetensors` (Grounding DINO ~1.4 GB both). `download_models.sh` uses
  `snapshot_download` with `allow_patterns` for configs/tokenizer/safetensors to
  avoid duplicate weights; revisions are pinned.

### 14. Test-only privileged fixtures vs false positives

- **Requirement:** AST checker must not reject comments/docstrings and test-only
  privileged fixtures must be isolated/documented.
- **Resolution:** checker ignores module/class/function docstrings and comments;
  fixtures live in `tests/fixtures/privileged/*.py.txt` with README, outside `src`.

### 15. Ollama startup delay during GPU discovery on WSL2

- **Symptom:** a newly spawned `ollama serve` logged "Listening on 127.0.0.1:11434"
  but a bounded 30 s readiness poll still failed; logs showed llama-server GPU
  discovery watchdog timing out ~30 s even with `CUDA_VISIBLE_DEVICES=""`.
- **Resolution:** `smoke_07_ollama_llm.py` uses a 90 s startup readiness deadline,
  CPU-only environment/option (`CUDA_VISIBLE_DEVICES=""`, `num_gpu=0`), bounded
  inference timeout, explicit model unload, and terminates any server it spawned.
  The service was stopped after validation tests.

### 16. `open3d-cpu` import needs `libEGL.so.1` in minimal containers

- **Symptom:** first GitHub Actions run on `ros:jazzy-ros-base` failed during
  dependency verification with `ImportError: libEGL.so.1: cannot open shared
  object file` when importing `open3d`.
- **Root cause:** the `open3d-cpu` wheel links `libEGL.so.1`, `libGL.so.1`, and
  X/udev/usb runtime libraries even for headless CPU geometry; minimal ROS base
  images do not include those system libraries.
- **Resolution:** CI installs only `libegl1`, `libgl1`, `libx11-6`, `libudev1`,
  and `libusb-1.0-0` as OS/runtime prerequisites; the official
  `ros:jazzy-ros-base` image already provides Python 3.12, colcon, rosdep, git,
  and build tools. Avoiding `python3-venv`/`ros-dev-tools` in CI also removes a
  dependency on transient Ubuntu security-mirror package updates (observed a
  404 mirror inconsistency for `python3.12-venv` during a rerun); `setup_env.sh`
  uses its verified user-local `get-pip.py` fallback instead. Local Ubuntu
  desktop/WSL already had the runtime libraries; no Python package change was
  needed.

## B. Simulation and ROS 2 integration issues encountered and resolved

### 17. Menagerie material name collisions with object colors

- **Symptom:** composing object materials named `green`/`white` with the pinned
  `panda.xml` failed with `XML Error: repeated name 'green' in material`.
- **Root cause:** the Menagerie Panda asset already defines materials named
  `white`, `black`, `green`, and `light_blue`.
- **Resolution:** procedural scene materials are prefixed (`mat_<color>`,
  `mat_region_<name>`), leaving pinned source assets untouched.

### 18. `diagnostic_msgs/DiagnosticStatus.level` Python type

- **Symptom:** publishing diagnostics aborted with
  `Assertion 'PyBytes_Check(field)' failed` in rosidl conversion.
- **Root cause:** `byte`/`octet` fields are represented in Python as single-byte
  `bytes` objects (e.g., `b'\x00'`), not integers.
- **Resolution:** `sim_node` sets `level = bytes([level])`.

### 19. Camera pixel-center convention and projection validation

- **Symptom:** initial projection check using `cx=W/2`, `cy=H/2`, and
  `fx=fx=width/2/tan(fovy/2)` produced systematic offsets.
- **Root cause:** MuJoCo uses vertical `fovy` (so focal length scales with
  height) and pixel indices are centered at integer coordinates, giving
  `fx=fy=0.5*H/tan(fovy/2)` and `cx=(W-1)/2`, `cy=(H-1)/2`.
- **Resolution:** calibration uses these formulas; rendered-depth back-projection
  total error measured 1.504 mm (dominated by pixel quantization), rendered
  depth error ≤0.0002 mm. MuJoCo depth is already metric z-depth along the
  camera axis; no second depth conversion is applied.

### 20. Cylinder grasp palm collision

- **Symptom:** controlled validation lifted 5 cm cubes reliably but a
  top-down grasp at the center of an 8 cm cylinder triggered a
  `robot_object_contact` safety stop (palm collision with the cylinder top).
- **Root cause:** the hand collision mesh palm bottom lies ~0.0376 m above the
  TCP; a centered grasp on a tall cylinder placed the object top above that
  clearance.
- **Resolution:** the fixture places the TCP 0.025 m below the object top, giving
  ~12 mm palm clearance for both 5 cm cubes and 8 cm cylinders; contact remains
  gripper–object and safety stays nominal.

### 21. Scenario reset restored old controller hold targets

- **Symptom:** after `ResetScenario` during active motion, home joint positions
  drifted away from the configured home pose and subsequent safety reset could
  report "robot is not in a safe stopped state".
- **Root cause:** controllers were reset to the pre-reset moving state before
  the new world was built; their hold targets still referenced the old pose.
- **Resolution:** `SimWorld.reset` resets controllers against the new initial
  joint state after rebuilding the world, cancels active goals with a reset
  status, and re-applies hold if an e-stop remains latched.

### 22. ROS shutdown ordering and invalid-context publish errors

- **Symptom:** on SIGINT the physics thread sometimes published after rclpy had
  invalidated the context, and renderer teardown could exit with a signal.
- **Root cause:** default rclpy signal handlers shut down the context before the
  node stopped its threads/rendering worker.
- **Resolution:** `sim_node.main` installs SIGINT/SIGTERM handlers after
  `rclpy.init`, runs a bounded `spin_once` loop, cancels active goals, stops the
  physics thread and closes the rendering worker before destroying the node and
  shutting down rclpy. Shutdown now exits cleanly with code 0.

### 23. Rendering-worker lifecycle with resets

- **Symptom:** repeated scenario resets with active rendering risked stale
  frames and GL context lifecycle problems.
- **Root cause:** renderer context and worker lifetime tied to old model
  generation.
- **Resolution:** scenario reset increments a reset generation, drops pending
  stale-generation requests, closes the old worker outside the physics lock,
  and starts a fresh worker with the new model and generation getter. Tests
  verify no pre-reset observations enter the post-reset stream.

### 24. Renderer startup only needed when camera enabled

- **Symptom:** even with `camera_rate=0`, creating a rendering worker incurred
  EGL context startup cost and ~300 MiB extra memory.
- **Resolution:** `sim_node` skips creating the rendering worker when
  `camera_rate <= 0`; rendering diagnostics report worker not alive in that
  mode. With camera disabled, measured `sim_node` RSS is ~414 MiB versus
  ~633 MiB with 640×480 rendering.

## C. Motion planning, execution, and safety monitoring

### 25. Motion services unavailable or planning fails with missing assets

- **Symptom:** `motion_service_node`/IK startup errors about the Franka Menagerie
  model, or `/motion/*` services absent.
- **Root cause:** pinned assets are gitignored and must be fetched; workspace must
  be built after interface/resource changes.
- **Resolution:** run `source scripts/env.sh`, `./scripts/fetch_assets.sh`,
  `colcon build --symlink-install`, then launch
  `ros2 launch embodied_bringup motion.launch.py ...`. Verify
  `ros2 service list | grep /motion/`. `config_dir`/`motion_config`/
  `safety_config` override configuration roots for fixtures; defaults resolve
  repository/package resources. Do not modify `config/motion.yaml` after freezing
  validation manifests without re-freezing and re-running affected cohorts.

### 26. Controller interpolation mismatch and conservative TOPPRA scaling

- **Symptom:** a timed trajectory that satisfies TOPPRA limits at its sample
  points exceeded limits or deviated when interpreted by the earlier
  smooth-step controller; validation failures on limit/controller-reference
  checks occurred at coarse sampling.
- **Root cause:** historical controller used zero-velocity smoothstep and ignored
  point velocities/accelerations; TOPPRA/constraint samples between points can
  exceed discrete limits; downstream Hermite interpolation has overshoot/lag.
- **Resolution:** the controller now accepts optional velocity/acceleration
  fields and uses cubic Hermite interpolation (zero velocities reduce exactly to
  legacy smoothstep). `TrajectoryValidator` samples the actual controller
  reference at the 5 ms control period; TOPPRA uses spline resampling/revalidation
  and conservative uniform time scaling (limit scale 0.95 plus controller-rate
  scaling including a 2× tracking-lag buffer) while retaining path geometry.
  Do not disable conservative scaling to chase shorter durations; three key
  segments and feasibility may require it.

### 27. Planned execution fails near goal tolerance or with tracking error

- **Symptom:** earlier final execution attempt 07 ended with tracking/goal
  boundary failure despite a collision-free planned path.
- **Root cause:** controller final-error tolerance boundary at default 0.03 rad
  and insufficient margin for measured settling; tracking deviation from
  aggressive trajectory timing.
- **Resolution:** `TrajectoryExecutor` requests a tighter explicit goal
  tolerance (half the configured 0.03 rad, clamped ≥0.005 rad) so settling occurs
  away from the controller tolerance boundary, monitors feedback tracking error
  at 0.08 rad, and uses conservative timing. Earlier failed attempt evidence is
  preserved under `artifacts/motion_planning/execution/attempts/`; the corrected
  configuration was revalidated on all 50+50 frozen final cases with zero
  failures/contacts.

### 28. Multiple rclpy executors in one process

- **Symptom:** action/service futures hang or feedback is missed when a test
  script spins its own executor while also using `TrajectoryExecutor`.
- **Root cause:** two executors/nodes sharing one rclpy context can contend if
  callbacks are not assigned properly.
- **Resolution:** pass an existing node to `TrajectoryExecutor(..., node=...)`
  and let its single background `MultiThreadedExecutor` drive all callbacks, or
  use one executor per context. Integration tests and validation scripts follow
  this pattern. ROS integration tests use `ROS_DOMAIN_ID=77`; validation scripts
  default to `ROS_DOMAIN_ID=91`; do not run concurrent batches on the same
  domain ID.

### 29. Validation runner feedback wait race after repeated executions

- **Symptom:** repeated safety validation could act on stale feedback samples
  from the previous execution, leading to resets/faults during a new motion.
- **Root cause:** the external `TrajectoryExecutor` clears feedback at execution
  start, but a polling helper that only checks `len(samples) >= 1` can observe
  old samples before the worker thread starts clearing them.
- **Resolution:** `motion_planning_validation.py` waits for feedback whose
  embedded simulation timestamp is at/after the clock captured before starting
  the new execution. Failed validation logs are preserved under
  `artifacts/motion_planning/results/attempts/`; rerun produced all required
  outcomes.

### 30. Motion collision/clearance or carried-object rejections

- **Symptom:** plan rejected `START_IN_COLLISION`, `GOAL_IN_COLLISION`,
  `INVALID_PATH`, or carried path rejected as `carried-obstacle_*`.
- **Root cause:** explicit geometry/margins or intermediate-state collision;
  carried geometry attached only in the isolated planning model; discrete
  validation resolution; adjacent-link exclusions apply only to documented
  parent-child self pairs.
- **Resolution:** verify collision-object `geometry_type`, dimensions, pose,
  frame, and provenance; keep the known static table geometry matching the
  simulation; use isolated `PlanningScene` snapshots/version checks; use
  `attach_carried_object`/`detach_carried_object` and avoid duplicate
  environment/carried object ids. Inspect `CollisionCheckResult`/path result
  `violating_pair`/`violation_category`. Clearances (15/8/12 mm environment/
  self/carried) and ~0.02 rad validation resolution are conservative engineering
  settings, not continuous guarantees. Allowed-contact policies are narrow,
  context-scoped, and must not be used to disable whole-object collisions.

### 31. Safety monitor triggers e-stop or fails to reset

- **Symptom:** `/safety/monitor_status` shows `FAULT`/`ESTOP`, new motion is
  rejected, or `/safety/reset` fails.
- **Root cause:** monitor checks joint limits/velocity, stale/missing streams,
  clock stalls, workspace bounds, simulator faults/contacts, and controller
  errors with grace/sustained timing; the simulator is authoritative and requires
  goals stopped, low velocities, and no active contact faults before reset.
- **Resolution:** inspect `/safety/status`, `/safety/monitor_status`, and
  `/diagnostics` (`safety_monitor` and `safety` statuses). Correct the fault or
  synthetic test stream, clear active contacts/faults, wait for stopped state,
  then call `/safety/reset`; the monitor latch clears when the simulator's
  explicit reset is observed. Never modify live simulation joint positions to
  fabricate a safety test; use isolated/synthetic monitor inputs as in the
  integration fixture. This remains simulation safety, not hardware
  certification. CPU temperature telemetry is unavailable in WSL2; keep heavy
  validation in bounded batches with cooldowns and do not substitute GPU
  temperature for CPU thermal monitoring.

## C. Perception integration issues and resolutions

### 32. Perception request returns `MISSING_OBSERVATION` or `RESET_INVALIDATED`

- **Symptom:** `/perception/detect` returns `STALE_OBSERVATION` with
  `failure_code=MISSING_OBSERVATION` or `RESET_INVALIDATED`, or an evaluator
  client sees an observation id not yet present in the node.
- **Root cause:** the camera topics are best-effort; the evaluator client can
  assemble all four messages for a frame a few milliseconds before the
  perception node commits its synchronized RGB-D bundle, or a frame can belong
  to an older reset generation. The node intentionally rejects missing/stale
  observations rather than substituting a different frame.
- **Resolution:** request an explicit `observation_id` after the node has
  committed it, retry with the next fresh frame in an evaluator capture loop, or
  leave `observation_id` empty to select the latest committed eligible bundle.
  After a scenario reset, discard old frames/ids; results from inference started
  before a reset are discarded with `RESET_INVALIDATED`. The frozen ROS
  validation preserved all capture retries and earlier failed attempts under
  `artifacts/perception/final/ros/attempts/`.

### 33. Perception worker timeout, cancellation, or crash

- **Symptom:** `PERCEPTION_BUSY`, `TIMEOUT`, `CANCELLED`, `MODEL_UNAVAILABLE`,
  `WORKER_STARTUP_FAILED`, or `WORKER_CRASHED`.
- **Root cause:** one inference request is active at a time; worker startup
  verifies pinned local model files; cancellation/timeout use bounded terminate/
  restart; crashes are isolated to the worker process.
- **Resolution:** retry after the active request completes; ensure local pinned
  snapshots exist (`./scripts/download_models.sh`); verify `model_root`/config
  hash and `resource_profile:=cpu_only` (GPU profiles are rejected as
  unverified). Check `/perception` metadata for `worker_diagnostics` and stage
  timings. Do not load duplicate model copies concurrently; CPU inference is
  tens of seconds per scene and uses ~2 GiB worker RSS.

### 34. Perception debug image not received or model-type warning

- **Symptom:** no `/perception/debug_image` message or a SAM `sam2_video`
  warning in logs.
- **Root cause/resolution:** debug images are published only when
  `return_debug_image=true` or `debug_image_enabled=true`; the publisher is
  reliable volatile depth 1, so a subscriber must be active before the request
  completes. The SAM 2.1 checkpoint warning is expected and recorded in model
  metadata; masks are still validated. See also issue 7.

## D. Scene-understanding and perception-to-motion issues

### 35. Scene update returns `STABLE_AGED` or is not planning usable

- **Symptom:** `/scene/update` succeeds but graph metadata reports
  `scene_freshness=STABLE_AGED`, `ROBOT_MOVED_DURING_INFERENCE`,
  `CAMERA_MOVED`, `STALE_OBSERVATION`, `RESET_INVALIDATED`, or
  `TF_UNAVAILABLE`, or `/scene/get_graph` reports `planning_usable=false`.
- **Root cause:** CPU-only perception inference takes tens of seconds. A graph
  stays planning-usable after the short `CURRENT` window only as
  `STABLE_AGED` when reset generation, robot joint positions (≤0.02 rad drift)
  and camera transform (≤0.01 m / ≤0.01 rad drift) remained unchanged and the
  observation is within the configured planning-age limits (600 s sim / 900 s
  wall). Robot/camera motion, missing TF/joint samples, reset, or age beyond
  limits make the graph non-planning-usable by design.
- **Resolution:** hold the arm/camera stationary during inference; inspect
  `/scene/diagnostics` (`scene_freshness`, `last_failure_code`, observation ages,
  transform provenance, tracker/TF stats). Do not relabel an invalid graph as
  usable or lower freshness thresholds to hide drift. Request a new update after
  a reset or motion; graphs from an old reset generation are invalidated and must
  not be used for planning.

### 36. `JOINT_STATE_UNAVAILABLE`, `MISSING_OBSERVATION`, or observation wait failures

- **Symptom:** `/scene/update` fails with `JOINT_STATE_UNAVAILABLE` (no
  `/joint_states` sample within tolerance of the observation timestamp),
  `MISSING_OBSERVATION` (no synchronized RGB-D bundle), or a timeout/cancel
  code.
- **Root cause:** the scene node requests perception for one exact synchronized
  RGB-D observation and pairs it with timestamp-correct TF and joint state.
  Best-effort camera/info streams can take longer to commit under host load;
  rapid reset transitions can drop stale-generation frames; and a teardown bug
  previously cleared the node's joint-state history on every `/diagnostics`
  message instead of only when `reset_generation` changed (fixed so repeated
  same-generation diagnostics retain joint history).
- **Resolution:** verify `/camera/*`, `/joint_states`, `/tf`, `/tf_static`, and
  `/diagnostics` are publishing with consistent stamps; increase
  `observation_wait_timeout` (for example `25.0` s) for slow hosts; avoid
  concurrent updates (they return `SCENE_BUSY`); retry after reset stabilizes.
  Failure codes and partial diagnostics are preserved in `/scene/diagnostics`
  and action metadata rather than substituted with stale data.

### 37. Scene update busy, cancelled, or perception dependency fails

- **Symptom:** `SCENE_BUSY`, `CANCELLED`, `PERCEPTION_TIMEOUT`,
  `PERCEPTION_BUSY`, `PERCEPTION_UNAVAILABLE`, or `OBSERVATION_IDENTITY_MISMATCH`.
- **Root cause:** scene updates are single-active; scene node calls the
  existing `/perception/detect` action and enforces one request at a time,
  bounded wait/timeouts, cancellation, exact observation identity, and result
  schema validation. Perception worker/model failures surface as structured
  failure codes.
- **Resolution:** wait for the active update to finish or cancel it, then retry;
  confirm perception models are local (`./scripts/download_models.sh`) and
  `/perception` diagnostics show a healthy worker; inspect `/scene/diagnostics`
  `last_failure_code` and stage timings. Do not run concurrent scene updates or
  multiple model-heavy stacks on a constrained host.

### 38. Scene-derived collision payload rejected or blocks motion

- **Symptom:** `/motion/update_planning_scene` rejects `collision_scene_json`,
  or planned motion collides with a conservative unknown obstacle/container.
- **Root cause:** motion service rejects `source_mode="offline_artifact_replay"`
  as non-authoritative; payloads must be planning-usable, generation/version
  consistent, and schema-valid. Hollow containers are decomposed into bottom +
  walls (cups into bottom cylinder + wall boxes), cups with unsupported hollow
  interiors use explicitly labeled conservative solid geometry, and unknown
  depth obstacles use conservative OBBs with occlusion/uncertainty padding.
- **Resolution:** obtain `collision_scene_json` from a live planning-usable
  `UpdateScene` result; inspect object metadata
  (`collision_representation`, `geometry_source`, padding/uncertainty). Offline
  recorded graphs are for evaluation/planning studies only and must be passed
  through explicit opt-in isolated-scene APIs, never as live planning scenes.
  If an obstacle is genuinely in the way, choose another goal or re-observe
  after motion; do not strip padding or weaken collision policies.

### 39. Independent safety monitor e-stops during long CPU inference

- **Symptom:** `/safety/monitor_status` shows `ESTOP`/`FAULT` with
  `joint_state_stale: joint state age ... wall` after a long CPU-only perception
  request, and motion is rejected with `safety state is ESTOP`.
- **Root cause:** on a heavily loaded CPU-only host, software model inference
  can starve ROS processes enough that wall-clock joint-state/clock age exceeds
  the independent monitor's configured stale limits (1.0 s joint / 1.5 s clock).
  This is a conservative safety response, not a scene bug; the simulator
  latches `ESTOP` across scenario resets.
- **Resolution:** keep the robot stationary, verify it is stopped and goals are
  inactive, then call `/safety/reset` (or rely on the validation harness's
  documented recovery) so the monitor releases its latch upon observing
  authoritative `NOMINAL`; avoid concurrent CPU-heavy workloads during live
  motion. Never weaken safety thresholds or edit live simulation state to avoid
  the latch. Live scene validation preserves and reports every monitor trip and
  recovery event.

### 40. Scene geometry, yaw, or unknown obstacles differ from simulator ground truth

- **Symptom:** estimated dimensions are approximate, yaw is reported
  unobservable or differs by symmetry period, or depth-derived unknown obstacles
  appear for missed semantic objects; some occluded objects are missing.
- **Root cause:** scene geometry is derived from single-view calibrated RGB-D
  and perception masks, not privileged simulator poses. Hidden back faces are
  inferred/conservatively padded; yaw is unobservable for rotationally symmetric
  shapes (cylinders/cups/spheres), period π/2 for cubes/squares and π for
  rectangular boxes; semantic misses can leave visible depth clusters labeled
  `unknown_obstacle`; best-effort capture and occlusion limit visibility.
- **Resolution:** treat estimates and uncertainty fields as first-class
  evidence; use evaluator-side independent metrics
  (`embodied_eval.scene_metrics`) for validation and never feed ground truth
  into autonomous scene code. Preserve `partial_observation`, geometry flags,
  abstentions, and conservative padding. Do not claim hidden-object recovery or
  exact exchange re-identification from a single view.

## E. Potential future issues and operational notes

- **NumPy ABI conflicts:** Do not `pip install --upgrade numpy` in `.venv` on
  Ubuntu 24.04/ROS Jazzy; keep NumPy 1.26.4 matching apt. If a dependency forces
  NumPy 2.x, isolate it in a worker process and document the deviation.
- **EGL/OSMesa on other hosts:** If EGL fails in CI/headless hosts, install
  Mesa EGL/OSMesa runtime libraries or use `MUJOCO_GL=osmesa` where available;
  do not require GUI. CI avoids rendering smoke tests to keep dependencies light.
- **NVIDIA GPU passthrough:** `nvidia-smi` works in this WSL2 host, but CUDA
  PyTorch is not installed/validated. For `gpu_split`/`gpu_full`, install
  `--torch cu124` only after verifying driver compatibility, memory, thermal
  telemetry, sequential residency, and release. CPU thermal telemetry is absent;
  prefer CPU-only validation for heavy workloads.
- **OMPL Python binding alternatives:** Official `ompl==2.0.3` wheel works on
  Python 3.12. If a future environment lacks it, evaluate `pyompl` wheel or a
  narrow C++ planning component before any fallback RRT-Connect implementation.
- **Local LLM connectivity:** Ollama must listen on loopback; use explicit
  timeouts, `think:false` for structured tasks, verify the selected model tag
  and digest against `config/planning.yaml`, and unload models after use. Keep
  `CUDA_VISIBLE_DEVICES=""`/`num_gpu:0` for CPU-only runs.
- **Model memory usage:** the perception worker keeps Grounding DINO + SAM 2.1
  resident and measured ~2.0 GiB RSS; total validation process trees peaked
  ~3.3 GiB with simulator/monitor/motion and worker restarts. Do not run
  multiple model-heavy processes concurrently on constrained hosts; release
  workers after validation and monitor RAM.
- **Missing system dependencies:** `python3.12-venv`, `colcon`, `rosdep`, `cmake`,
  `g++`, `git`, `curl` are required; `setup_env.sh` reports actionable errors if
  absent. Do not assume sudo access.
- **RViz Franka description:** No dedicated `franka_description` ROS package
  found in the configured repositories; optional visualization gap. If needed,
  install a verified ROS description or generate URDF/TF consistently with the
  simulation integration MJCF mapping.
- **`py_trees_ros` absent:** Requires admin apt install (`ros-jazzy-py-trees-ros`);
  default plan is a thin custom ROS bridge for the executive integration unless
  installed and verified.
- **Docker:** Windows Docker Desktop CLI was on PATH but not validated for Linux
  containers; CI uses official `ros:jazzy-ros-base` container instead.

## F. Local symbolic-planning issues and resolutions

### 41. Planner reports `OLLAMA_UNAVAILABLE`, `MODEL_UNAVAILABLE`, or `MODEL_DIGEST_MISMATCH`

- **Symptom:** `PlanTask` returns `success=false` with one of those error codes
  and no `plan_json`.
- **Root cause:** local Ollama is not running or not reachable on the configured
  loopback endpoint, the selected model tag is not installed under the server's
  `OLLAMA_MODELS` directory, or the installed model digest differs from
  `task_planning.llm.expected_digest` in `config/planning.yaml`. The planner
  deliberately rejects non-loopback endpoints and mismatched weights; there is
  no cloud fallback.
- **Resolution:** start the local server with `OLLAMA_MODELS="$PWD/models/ollama"`
  and verify `OLLAMA_HOST=127.0.0.1:11434 "$HOME/.local/bin/ollama" list`; pull
  the selected model or update the expected digest only from verified local
  evidence. Confirm localhost networking and that the node received the intended
  `model`/`expected_digest` parameters. Never silently bypass digest or
  loopback checks.

### 42. Model output fails schema/semantic validation or exhausts repair attempts

- **Symptom:** `PLANNING_FAILED` with `MODEL_PLANNING_FAILED`, or repair attempts
  recorded in the trace; raw model output may contain wrong step order,
  self-supporting stacks, omitted constraints, extra fields, or truncated JSON.
- **Root cause:** compact CPU models can drift from nested symbolic constraints
  or repeat degenerate outputs; unbounded JSON-schema unions expose raw pose or
  wrong destination shapes; deterministic grounding errors (for example
  mismatched destination field names or missing empty arrays) confuse the model.
  The node only accepts plans that pass strict Pydantic schema checks and
  deterministic symbolic simulation/goal/constraint validation; invalid output
  is never exposed as an executable plan.
- **Resolution:** inspect the preserved trace/case attempts for the exact
  validation error; verify `config/planning.yaml` prompt version and hashes,
  schema-constrained `think:false`, compact prompt/scene bounds, and exact
  grounded requirements. Repair uses compact schema-valid step patterns and
  exact copy requirements, limited to `max_repair_attempts <= 2`; a failed case
  remains a recorded failure rather than being silently replaced by
  deterministic steps. Keep prompts/schema/destination field shapes consistent
  when changing models; calibrate on the separate calibration split before
  freezing a new final manifest.

### 43. `STALE_SCENE`, `SCENE_NOT_USABLE`, `SCENE_REFERENCE_MISMATCH`, or `SCENE_CHANGED`

- **Symptom:** planning fails before generation (`STALE_SCENE`,
  `SCENE_NOT_USABLE` validation error, scene-reference mismatch) or after a late
  result (`SCENE_CHANGED`) even though the model produced output.
- **Root cause:** the supplied `scene_graph_json` is older than the latest
  `/scene/graph` publication, differs in scene identity/reset generation, has
  non-planning-usable freshness, or the published scene changed while a
  single-active inference request was running. `task_planner_node` records the
  latest scene snapshot at request start and rejects any late plan when the
  scene identity/version/generation/freshness changed during inference.
- **Resolution:** request planning with a fresh planning-usable scene from
  `scene_node` (`scene_reference:="latest"` or an explicit `/scene/get_graph`
  result), pass matching expected version/reset fields when required, and
  re-observe/replan if the scene changes. Do not disable freshness or
  reset-generation checks to hide a race.

### 44. `BUSY`, cancellation, timeout, and residual Ollama CPU generation

- **Symptom:** a second concurrent goal returns `BUSY`; a cancelled or expired
  goal returns `CANCELLED` or `REQUEST_TIMEOUT`; Ollama may continue using CPU
  briefly after cancellation.
- **Root cause:** one active request is enforced per planner node. Cancellation
  and deadlines abort the in-flight local HTTP request socket and discard any
  late response, but Ollama may finish the aborted CPU generation internally
  because HTTP client abort does not retroactively stop all server-side compute.
  The node releases its lock immediately and stays responsive.
- **Resolution:** wait for the active goal/result or send a cancel request and
  inspect the `CANCELLED`/`REQUEST_TIMEOUT` result without expecting the late
  model output to be accepted; avoid issuing another model-heavy request until
  the local server is idle, or let deterministic guarded requests run since
  they do not call the model. Use bounded request/node timeouts, keep one
  compact model resident at a time, and unload with `keep_alive:0` when done.

### 45. High CPU latency, memory pressure, or unsuitable `qwen3:4b` calibration

- **Symptom:** planning calls take tens of seconds to minutes on CPU, host load
  rises, or a larger compact model (`qwen3:4b`) exceeds practical latency
  budgets and causes memory pressure.
- **Root cause:** local CPU-only generation scales with model size and output
  length; the 4B calibration showed much higher per-call latency and RSS than
  the 1.5B/2B candidates, with failures under the bounded timeout. The selected
  default `qwen2.5:1.5b-instruct` is compact and was evaluated on the same
  frozen set as `qwen3:1.7b`; deterministic guards handle ambiguity and
  infeasible cases without any model call.
- **Resolution:** run one model at a time with `num_thread` matched to available
  CPU, keep request/scene bounds compact, use keep-alive only during bounded
  batches, unload after runs, and preserve timeouts/failures rather than
  relaxing thresholds. Use the validation runner's resumable per-case records
  and `--unload` support; do not run multiple model-heavy stacks concurrently on
  a constrained host. See [TESTING.md](TESTING.md) and [BENCHMARKS.md](BENCHMARKS.md)
  for measured latency/RSS and model-comparison results.

### 46. Frozen planning manifest config hash mismatch

- **Symptom:** `planning_validation.py verify-manifest` or a final run fails
  with a configuration hash mismatch.
- **Root cause:** `config/planning.yaml`, `skills.yaml`, `scene.yaml`,
  `safety.yaml`, `skill_catalog.yaml`, scene files, or manifest contents changed
  after the manifest was frozen; final records verify these hashes to prevent
  post-hoc config drift.
- **Resolution:** do not edit frozen configuration during final evaluation.
  Make intentional pre-final config changes, run
  `planning_validation.py write-manifest` to archive the prior manifest hash
  and freeze the new one, then verify with `verify-manifest` before running
  models. Preserve earlier manifest/run attempts under the gitignored artifacts
  directory; never hand-edit the frozen manifest or case results.

## G. Behavior-tree executive and fault-injection issues

### 47. `SAFETY_STALE` or `SAFETY_NOT_NOMINAL` before any skill dispatch

- **Symptom:** `ExecuteInstruction` completes immediately with `FAILED` and
  `SAFETY_STALE`/`SAFETY_NOT_NOMINAL`, or a running instruction stops with
  `ESTOPPED`, before or during skill execution.
- **Root cause:** the executive gates every instruction and step on fresh
  `NOMINAL` simulator `/safety/status` and independent `/safety/monitor_status`
  streams. Missing/stale streams (for example because an executor thread was
  not spinning when subscriptions were created, or because a long CPU inference
  paused streams past the configured age) or a latched safety fault block
  motion. The executive never auto-clears an emergency stop.
- **Resolution:** verify both safety topics are publishing and fresh, confirm
  no e-stop is latched, and inspect `/diagnostics`. After a genuine or
  host-contention monitor latch, explicitly clear it with the existing safety
  reset workflow before issuing a new instruction. Do not increase
  `max_safety_status_age_s` or weaken monitor thresholds to hide starvation;
  reduce concurrent CPU load and keep heavy perception/LLM inference
  sequential.

### 48. Invalid or unsafe plan rejected before execution (`INVALID_PLAN`)

- **Symptom:** the result fails with `INVALID_PLAN`/`INFEASIBLE`/
  `NEEDS_CLARIFICATION` and the trace contains `plan_rejected`, or a recovery
  `SYMBOLIC_REPLAN` is rejected.
- **Root cause:** every planner output (initial or repaired) is independently
  validated against strict schemas, deterministic instruction grounding, scene
  usability/version/reset generation, catalog steps/parameters, symbolic state,
  goals/constraints and completed-step history before the behavior tree is
  built. Corrupted, unknown-object, raw-pose/raw-command, unsafe or
  goal-simplifying outputs never reach skills.
- **Resolution:** inspect the validation errors in the trace/result and the
  planner outcome. Re-observe a stale scene, resolve ambiguity through the
  returned clarification, or fix planner configuration/model; do not bypass
  validation. `validator_enabled=false` options are rejected by design.

### 49. Executive ends `STALE_SCENE`/`SCENE_CHANGED`, waits for perception, or exhausts refresh budget

- **Symptom:** an instruction requires targeted/inventory re-observation,
  reports `PERCEPTION_NEEDED`/`SCENE_CHANGED`, or ends after scene-refresh
  recovery exhaustion.
- **Root cause:** cached scene observations must be within freshness/age limits,
  planning-usable, same reset generation and contain valid visible geometry for
  required objects. Each observation runs local CPU vision (tens of seconds),
  and bounded refresh budgets limit repeated attempts. A physical object
  displacement or occlusion can invalidate cached geometry; the executive
  re-observes rather than trusting old or carried-over geometry.
- **Resolution:** keep the scene node and perception worker healthy and allow
  bounded sequential observations; inspect the `UpdateScene` outcome,
  observation IDs/versions and `GetSceneGraph` freshness. Reduce concurrent load
  rather than widening budgets indefinitely or feeding privileged simulator
  poses into autonomous paths.

### 50. Recovery loops, `BUDGET_EXHAUSTED`, or safe termination not moving

- **Symptom:** repeated retries/re-observations stop with an explicit failure,
  or the executive reports `SAFE_TERMINATE` without moving the arm.
- **Root cause:** recovery policies are ordered, bounded chains with global
  budgets (wall/simulation deadlines, per-step retries, alternative grasps,
  scene refreshes, motion/symbolic replans and total recovery actions) that
  persist across tree rebuilds. Safe termination moves only when configured
  policy authorizes it, safety/monitor states are fresh and nominal, a usable
  planning scene exists, the robot is holding (when required), and the existing
  deterministic skill/motion pipeline validates the motion. Otherwise it stops
  and reports actual holding state.
- **Resolution:** inspect `recovery_summary_json`, trace recovery events, and
  the `safety_outcome_json.safe_termination` fields. For unreachable or unsafe
  situations, an explicit safe stop is expected; do not auto-clear e-stops,
  add teleport/weld shortcuts, or disable safety/verification to force success.

### 51. Verdicts `UNCERTAIN`, `FAILED`, or `SKIPPED_UNVERIFIED` at goal verification

- **Symptom:** skills complete but final goal verification is not `VERIFIED`.
- **Root cause:** final success requires independent evaluation of original goal
  predicates and constraints from a fresh perception-derived scene graph and
  reconciled skill holding state. Carried-over or unavailable observations are
  reported as uncertain; `do_not_move` is not claimed from unobserved
  stationarity. With `closed_loop_verification=false`, the result is explicitly
  labeled `SKIPPED_UNVERIFIED` and is not equivalent to verified physical
  success; the ablation is for diagnostics only. Without `recovery_enabled`,
  recoverable failures stop without recovery chains while mandatory safety
  gates remain active.
- **Resolution:** inspect `goal_verification_json` and final scene observation
  freshness/detections; ensure the final verification observation captures the
  destination/object geometry, and check actual `GetSkillState` holding state.
  Keep closed-loop verification enabled for normal operation and never
  manufacture success from stale/carried geometry.

### 52. `InjectSimFault` or fault-injection proxies unavailable/not triggering

- **Symptom:** evaluation tooling reports `/sim_eval/inject_fault` unavailable,
  or a proxy-injected fault is never recorded.
- **Root cause:** the fault service exists only when `sim_node` starts with
  `eval_mode:=true`; the service returns explicit failure for unsupported fault
  types/unknown or static objects. Transport proxies in
  `embodied_eval.fault_injection` must be launched as separate processes with
  their proxy service names wired to the intended client/node remapping, and
  request triggers are bounded (mode-specific for planner corruption). Nominal
  qualification must run with `eval_mode=false` and real local models; fault
  scenarios use evaluation-only interfaces exclusively from evaluator tooling.
- **Resolution:** check service discovery (`ros2 service list`) and isolated
  `ROS_DOMAIN_ID`, verify node remappings (`/scene/get_graph` proxy vs real
  service, `/planner/plan_task` proxy vs target, perception action proxy wired
  into `scene_node`), and inspect the separate evaluator JSONL injection
  records. Never route autonomous packages through `/sim_eval` or import
  `embodied_eval` from autonomous code.

## H. Unified full-system bringup, CLI and benchmark infrastructure issues

### 53. `system.launch.py` fails with missing scenario/config file

- **Symptom:** `sim_node` or another node fails with `configuration file not
  found: .../share/embodied_bringup/config/scenarios/...yaml` or missing
  `profiles/cpu_only.yaml`.
- **Root cause:** installed package data was incomplete or flattened by an
  older build (for example profiles/scenarios not installed into their
  subdirectories), or a manually supplied `config_dir` points to a directory
  without the complete config tree.
- **Resolution:** rebuild the workspace with `colcon build --symlink-install`;
  `embodied_bringup` now installs `config/*.yaml`, `config/profiles/*.yaml`
  and `config/scenarios/*.yaml` from its package share and `system.launch.py`
  defaults `config_dir` to that installed tree. If overriding `config_dir`,
  pass a complete config directory (all node YAML files + profiles + scenarios).
  Do not hardcode a source checkout path in launch files.

### 54. `system_readiness_node` never publishes `/system/ready` even though nodes start

- **Symptom:** readiness stays false, `system_benchmark_runner` waits until
  startup timeout, or CLI reports `SYSTEM_NOT_READY`.
- **Root cause:** readiness requires all action servers, services, best-effort
  joint states, latched simulator/monitor safety streams and a settle window.
  Common causes: wrong `ROS_DOMAIN_ID` between the launch shell and the client,
  a required node died (e.g., missing installed config), incompatible QoS
  (joint states are best-effort), or the independent safety monitor latched
  e-stop due a host scheduling stall.
- **Resolution:** use the same `ROS_DOMAIN_ID`/localhost discovery environment
  for launch and client (source `scripts/env.sh` in both shells; runner/audit
  scripts propagate the explicit domain internally). Inspect launch logs for
  node failures, `/safety/status` and `/safety/monitor_status`, and
  `/system/readiness_status` (which now includes blocking reasons, safety/
  monitor faults/messages and a failure-category hint; startup logs print
  distinct `SYSTEM_SAFETY_LATCHED` and periodic `SYSTEM_NOT_READY` reasons).
  During qualification, runner/audit readiness failures fail promptly with
  categorized evidence (`HOST_SCHEDULING_STALL`, `SAFETY_LATCHED`,
  `READINESS_TIMEOUT`, `STARTUP_RACE`, `CODE_FAILURE`, `OTHER`) instead of
  waiting out the timeout on a latch. On a latched e-stop verify the robot is
  stationary and use the explicit `/safety/reset` workflow for a new run; never
  auto-clear or raise stale thresholds. Under WSL2 host stalls (simulator state
  publication delayed 1–4 s), the independent monitor conservatively latches
  e-stop during startup or execution; preserve the failed attempt/logs, cool
  down, run the bounded host preflight/scheduler canary, and retry as a fresh
  bounded attempt rather than bypassing safety. Only the bounded qualification
  wrapper path may perform one recorded explicit startup-only reset before
  instruction submission (after confirming robot stationary, skill idle/empty
  holding and executive idle), never during active instruction or motion.

### 55. Instruction CLI exits with 10 or 64, or JSON/trace fields are empty

- **Symptom:** CLI returns exit 10 with `SYSTEM_NOT_READY`/`CLI_ERROR` or exit
  64 with usage error; clarification/plan/trace fields absent.
- **Root cause:** exit 10 indicates readiness/connection/internal failure
  before/while submitting; exit 64 indicates invalid arguments (missing/too-long
  instruction >1000 chars, timeout ≤0 or >1500 s, both positional and
  `--instruction`, both not provided). Exit 2/3/4/5/6/7/8/9 correspond to
  executive outcomes `NEEDS_CLARIFICATION`/`INFEASIBLE`/`PERCEPTION_NEEDED`/
  `FAILED`/`TIMEOUT`/`CANCELLED`/`ESTOPPED`/`SCENE_CHANGED` and are not CLI
  crashes. No trace/plan exists when an instruction is clarified/rejected
  before execution or when a goal never reaches the executive.
- **Resolution:** source `scripts/env.sh`, ensure the unified stack is running
  in the same ROS domain and wait for `/system/ready`; use `--json` or
  `--save-result PATH` to capture full structured fields including trace
  id/path when produced. The CLI deliberately exposes no flags to disable
  validation/safety/collision checks or inject arbitrary execution options; do
  not attempt to add them as a workaround.

### 56. Benchmark manifest verification/resume fails with hash or requalification errors

- **Symptom:** `benchmark_manifests.py verify` reports live hash mismatches;
  runner reports `manifest_hash mismatch`, `requalification_required`, or
  rejects a held-out manifest.
- **Root cause:** manifests bind required software/config hashes and a content
  hash. Editing source/config/scripts after freezing invalidates live hashes;
  previous attempt records referencing a different manifest/hash become
  `requalification_required` and are skipped rather than silently mixed.
  Standard/Extended/held-out manifests contain reserved seeds 9001–9100 and
  are rejected by default development execution mode.
- **Resolution:** freeze manifests after code/config edits with
  `python3 scripts/validation/benchmark_manifests.py write --replace` (archives
  the previous manifest under `benchmarks/manifests/archive/` and appends
  `manifest_history.jsonl`); verify with `verify`. Preserve earlier attempts and
  legacy artifacts; never hand-edit manifests or delete failed attempts.
  Explicit `--force` requalifies an incompatible record under the new manifest
  while keeping every old attempt file. Standard (seeds 9001–9050) is a nested
  first-50 subset of Extended (9001–9100) with identical per-seed
  family/instruction/scenario/configuration; no held-out seed has been
  executed or consumed. Use `--execution-mode held_out_evaluation` only for
  explicit held-out evaluation, and never use held-out seeds for
  development/tuning. `--skip-live-hash-check` is diagnostic only and should not
  be used to mix incompatible runs.

### 57. Runner reports `PARTIAL` or `COMPLETE` unexpectedly / partial run confusion

- **Symptom:** summary `complete=false` with `aggregation_status=PARTIAL`, or
  first-attempt success differs from final success.
- **Root cause:** aggregate status is `NOT_RUN` with zero evaluated episodes,
  `PARTIAL` while any scheduled episode lacks a compatible terminal record, and
  `COMPLETE` only when all scheduled episodes have terminal compatible records.
  First-attempt and retry/final outcomes are deliberately separate; missed,
  failed, interrupted, timed-out, cancelled and safety-stopped episodes remain
  in denominators. Incompatible old-manifest records are excluded from current
  aggregation and shown as `requalification_required`.
- **Resolution:** resume with compatible manifest/config and bounded
  `--max-episodes` (1–3, default 1), using `--retry-failed`/`--force`
  explicitly for retries; inspect `attempts/`, `cases/`, `attempt_runs/` logs
  and `summary.json`. Do not report a partial run as a complete benchmark or
  replace difficult cases/seeds. Aggregation now counts fault-injection
  episodes only from actual recorded/evaluator metadata (not empty
  placeholders), counts primary structured `HOST_SCHEDULING_STALL` failures,
  and reports terminal `error` explicitly; `cli_invoked` is distinct from
  confirmed `instruction_submitted` when the CLI exits before readiness.
  When host scheduling stalls repeatedly force monitor e-stops before
  instruction submission, preserve attempts and stop bounded retries instead of
  weakening safety thresholds or endlessly retrying. Preflight blocks on
  scheduling canaries (≥0.75 s blocker, ≥0.5 s warning) are intentional: save
  the preflight report, wait for a quiet host window, and never pass a
  weakened canary or safety threshold. Corrected Smoke v2 manifests are also
  checked by `scripts/validation/benchmark_protocol_validation.py` during
  build/freeze/verify and runner loading; protocol errors identify the exact
  episode/selector/instruction/fault-metadata mismatch to fix in a versioned
  manifest revision (preserve old manifests/attempts and record exact field
  diffs). Invoke live runner batches through
  `scripts/benchmark_runner_supervised.py` so an outer maintenance
  timeout/SIGINT/SIGTERM cancels the instruction CLI gracefully instead of
  hitting the runner's rclpy signal handlers and invalidating the evaluator
  context; inspect `supervisor_events.jsonl` and per-attempt
  `supervisor_interruption.json` for escalation actions and preserved partial
  metadata; interruption metadata also records the wrapper's own script path
  and SHA-256 (the wrapper is outside the manifest software-hash map).

### 58. Live startup stalls/latches persist even though idle preflight passes

- **Symptom:** idle canary/preflight passes (<0.05 s), but during model
  warm-up or unified startup the independent safety monitor latches
  `joint_state_stale`/`clock_stall`, `/clock`/`/joint_states`/`/tf` inter-arrival
  gaps exceed several seconds, or `sim_node` logs multi-second slow phases.
- **Root causes observed with committed diagnostics:**
  1. External WSL2 host memory/CPU contention. On a 16 GB host with a 10 GB
     WSL2 memory limit and host applications/browser/antivirus active, free
     Windows physical RAM can be <1 GB at guest idle and fall to tens of MB
     during model loading/startup; host CPU can reach 100% and the host can
     suspend guest execution for multi-second intervals. Controlled native
     per-CPU canaries showed idle gaps ~0.02 s, but episodic 0.4–2.5 s
     all-CPU pauses under host saturation; results vary by host activity and
     are not monotonic in guest CPU count.
  2. **Resolved architectural contributor:** in-process renderer Python GIL
     contention. `CameraRenderer` construction in the old `sim_node`
     rendering-worker thread (headless EGL/llvmpipe) could hold the GIL
     0.56–1.26 s, blocking the same-process physics/state-publishing threads;
     under host pressure this extended to a 2.9 s control step with
     3.05–3.16 s ROS stream gaps and a `joint_state_stale` latch while
     independent per-CPU canaries were mostly responsive. Headless rendering
     now runs in a dedicated spawned process by default (D13) with immutable
     snapshot exchange, forced thread caps, affinity off the reserved safety
     CPU, and bounded crash/shutdown handling; offline and `sim_node`-only ROS
     tests verify bit-exact RGB-D output and removal of parent GIL stalls.
- **Resolution/mitigation:** process-isolated rendering is the validated
  default (`simulation.rendering.backend: process`, `latest_frame_only: true`,
  positive `startup_timeout_s`/`shutdown_timeout_s`; the legacy in-process
  thread worker is retained only for compatibility/unit tests and is rejected
  by configuration validation). Earlier committed fixes cap tokenizer rayon
  threads (`TOKENIZERS_PARALLELISM=false`), pin/nice the spawned Ollama
  `llama-server` runner as well as `ollama`, pin the harness/CLI/evaluator
  client off the reserved safety CPU, and correct resource-sampler CPU
  accounting (post-read `/proc` timestamps). These fixes remove the renderer
  GIL cause but do not remove external host memory/CPU saturation. Retry live
  qualification only on a host with adequate physical RAM/CPU headroom (free
  host RAM not leaving tens of MB during stack/model load; loaded canary max
  <0.25 s over 10 s; no heavy paging; thermal conditions verified). A recent
  host preflight observed Windows free physical RAM 1186.5–1309.8 MiB of
  15676.8 MiB, physical load 91–92%, commit headroom 4273 MiB, and no WSL2
  thermal telemetry, and correctly blocked a full-stack retry without launching
  or consuming benchmark attempts. Never weaken safety thresholds, stale
  timers, canaries or validation to bypass these failures; preserve evidence
  and report BLOCKED until host conditions are adequate.

### 59. `task_planner_node` crashes with `InvalidParameterTypeException` for `keep_alive`

- **Symptom:** launching `system.launch.py` with its default parameters (or
  passing an integer-like `planner_keep_alive:=0`) fails in
  `task_planner_node` with `Trying to set parameter 'keep_alive' to '0' of type
  'INTEGER', expecting type 'STRING'`.
- **Root cause:** launch defaults that look like bare integers can be parsed as
  integer parameter values rather than duration strings expected by the
  planner's Ollama `keep_alive` parameter.
- **Resolution:** the launch default is now the duration string `0s`
  (immediate model unload); pass a duration string such as `planner_keep_alive:=0s`
  or `planner_keep_alive:=10m`. Also note auxiliary nodes are pinned off the
  reserved safety CPU on ≥8-CPU hosts (`auxiliary_cpus=auto`,
  `safety_core_placement=auto`); use explicit launch arguments only when you
  have verified CPU affinity and priority for your host.

### 60. Renderer process did not start, crashed, or stops publishing camera frames

- **Symptom:** `/diagnostics` rendering status shows `render_worker_ready=false`
  or `render_worker_alive=false`, `render_startup_failed=true` with
  `render_startup_error`, non-empty `render_last_error`, non-zero
  `render_failures`, or `render_last_exit_code` after a crash; camera topics
  stop updating while `/clock`, `/joint_states`, `/tf`, motion and safety
  services continue.
- **Expected behavior:** the default process-isolated renderer
  (`simulation.rendering.backend: process`) runs in a spawned child with its own
  MuJoCo model/EGL context and does not block simulator physics/state
  publication or safety callbacks. Startup timeout (default `startup_timeout_s:
  60.0`), malformed XML/model errors, renderer exceptions and unexpected child
  exits are recorded in diagnostics; there is no automatic restart loop.
- **Resolution:** inspect `render_startup_error`/`render_last_error`,
  `render_last_exit_code`, `render_process_id` and `render_worker_affinity`.
  Confirm `simulation.rendering.backend` is `process`, `latest_frame_only` is
  `true`, both timeouts are positive, and the configured renderer CPUs are
  allowed by the process affinity mask (on ≥8-CPU placement hosts the renderer
  uses the CPUs excluding the reserved safety CPU). A failed renderer is
  replaced by an explicit scenario reset (`/sim/reset_scenario`), which
  spawns a fresh renderer PID; resetting does not auto-clear a latched e-stop.
  Ensure headless EGL (`MUJOCO_GL=egl`) and sufficient host memory/CPU are
  available; do not switch the validated configuration back to the legacy
  in-process thread backend. Diagnostics expose `render_backend`,
  `render_process_id`, `render_worker_ready`, `render_worker_alive`,
  `render_startup_failed`, `render_startup_error`, `render_startup_s`,
  `render_failures`, `render_last_error`, `render_last_exit_code`,
  `render_reload_count`, `render_last_reload_s`, `render_worker_affinity`, and
  `camera_frames_dropped_generation`/`camera_frames_dropped_scenario`.
