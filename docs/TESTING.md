# Testing and Validation — embodied_agent

The repository has verified simulation/ROS 2 integration, event-driven
open-vocabulary visual perception, calibrated RGB-D 3D scene understanding and
spatial reasoning, kinematics/collision-aware motion-planning and
safety-supervision, perception-driven geometric manipulation skills (controlled
physical fixture plus live `/skills/execute` pilot), local symbolic task
planning with deterministic grounding/validation and bounded repair, and the
reactive behavior-tree executive with bounded recovery, cancellation,
fresh-observation goal verification and evaluation-only fault injection, plus
the unified full-system bringup/readiness probe, user-facing instruction CLI,
versioned benchmark manifests, resumable bounded runner and independent
system-level evaluator locally and in CPU-only CI. The frozen full-system
**Smoke 12** profile was executed and aggregated in bounded one-episode batches
(18 preserved attempts: 12 first + 6 one-time pre-instruction retries; 12/12
terminal records; host-stall-dominated — 1 independent task success from a
pre-existing relation, 0 skill executions; detailed tables in
[BENCHMARKS.md](BENCHMARKS.md)). The consolidated 80-episode cohort, deferred
nominal/fault populations, Standard/Extended profiles, ablations and held-out
evaluation remain **NOT RUN**; the default `eval_mode=false` unified startup
audit passed and one bounded end-to-end live instruction qualification episode
passed with real local models and independent public scene-graph evaluation
(prior host-stall attempts preserved). Perception, scene-understanding, motion-planning,
manipulation-skill, local symbolic-planning, executive and system-integration
studies below are component/bounded-live validation on frozen development
scenes, recorded or synthetic observations, controlled explicit fixtures,
bounded qualification runs or startup audits, not autonomous full-system
benchmark results.

## 1. Test categories and pytest markers

Configured in `pyproject.toml` (`--strict-markers`):

| Marker | Meaning | Current contents |
| --- | --- | --- |
| `unit` | Fast CPU tests without models/display | Configuration/scenario validation (including process-renderer backend/queue/timeout constraints), transforms, trajectory/gripper controllers, contact/safety, rendering-worker queue logic, evaluation hashing/traces, motion FK/Jacobians/Mink IK/cartesian paths/isolated planning scene/collision policies/allowed contacts/carried geometry/OMPL+direct planners/TOPPRA/validator/safety-monitor logic, perception mask codec/query/color/geometry/postprocessing/observation/config/model/worker-lifecycle/pipeline tests, evaluator perception matching/metrics, scene geometry/point-cloud/table-plane/object-estimation/obstacle/tracking/spatial-relation/graph/collision-conversion tests, evaluator scene localization/geometry/relation/unknown-obstacle metrics, isolated-live-state checks, symbolic-planning schema/catalog/grounding/ambiguity/feasibility/validation/repair/security/extraction tests and independent planning evaluator metrics, behavior-tree executive core/config/budget/recovery/revalidation/goal-verification/cancellation/blackboard/trace tests, evaluation-only fault-injection metadata/corruption/trigger tests, plus architecture-marked tests |
| `architecture` | Boundary/ownership static checks | AST privileged-boundary tests and fixtures; single actuator writer, privileged import gating, fixture isolation, no-object TF publication checks; process-isolated renderer boundary/default/immutable-entrypoint checks (no ROS/privileged/evaluator imports, no live `SimWorld`/model/data/`data.ctrl`); `embodied_motion` isolation checks (no live simulator/world/scenario/privileged imports, no live `data.ctrl`/qpos writes, allowlisted isolated model writes only); `embodied_perception` isolation checks (no privileged/evaluator/simulator runtime imports, no actuator writes, no `/sim_eval` references); `embodied_scene` isolation checks (no privileged/evaluator imports, no simulator runtime imports/actuator writes, no `/sim_eval` references); symbolic-planning isolation checks (no privileged/evaluator imports or references, ROS-independent core outside thin node, no execution/motion clients or shell/dynamic-code paths); executive isolation checks (no privileged/evaluator/fault-injection imports or references, no actuator/joint-trajectory generation or direct simulator writes, no `/sim_eval` clients except gated simulator service implementation, py_trees core ROS-independent outside thin adapters/node, public-interface-only coordination) |
| `integration` | ROS 2 integration (requires built workspace + `source scripts/env.sh`) | Existing ROS/interface/env_probe tests; `sim_node` topics/TF/actions/services/safety/reset tests; eval-mode privileged gating/client tests; rendering/ROS camera tests and renderer-process crash-isolation/explicit-reset recovery test (also marked `render`); motion service IK/plan/scene/validation/runtime boundary tests, real planned-trajectory execution/feedback/stale checks, cancellation/e-stop/reset, independent monitor-injected e-stop, FK-vs-simulator-TF comparison, concurrent planning/rendering safety responsiveness; perception ROS action mock-worker tests (inventory/targeted serialization/debug, invalid goals, stale/reset invalidation, busy/cancel/late-result suppression, timeout/termination/recovery, worker failure/crash, missing-model structured failure, clean shutdown) plus opt-in real-model ROS action test; scene ROS integration tests with synthetic calibrated observations/mock perception (update action/graph/markers/get_graph, freshness `CURRENT`/`STABLE_AGED`/robot-camera-motion rejection, reset invalidation/new IDs, missing TF/joint/observation/perception failures, cancellation/timeout/busy/callback responsiveness, invalid depth/table failure/unknown obstacles, runtime no-privileged-interface audit); symbolic-planning ROS integration tests with deterministic local mock Ollama HTTP server (PLAN/EXTRACT_QUERIES/REPAIR results/feedback/fields, scene service/mismatch, cancellation/timeout/late-response suppression, busy/unavailable server/missing model, stale/scene-change rejection, runtime graph audit); executive mock-ROS integration tests (`tests/test_ros_executive_integration.py`: nominal pipeline/feedback/result/snapshot/status/trace/planner+skill coordination, clarification/infeasibility propagation, busy/cancel/follow-up clean state, recovery/verification ablations, late-result/validation rejection); real-model planning/executive live qualification is a local script separate from CI |
| `sim` | Headless simulation tests | Simulation core (model, stability, motion, gripper, safety, reset/replay, TF), physics-validation fixture smoke, RGB-D calibration (also `render`) |
| `render` | Offscreen EGL RGB-D rendering tests | Camera calibration/geometry/alignment, isolated renderer process startup/frame GIL isolation/bit-exact equivalence/affinity/env caps/immutability, latest-only/generation/scenario/reload invalidation, bounded startup failure/timeout/runtime crash and cleanup, ROS RGB-D publication, renderer-crash isolation/explicit-reset recovery, slow-rendering safety, motion safety responsiveness during active rendering; requires headless EGL |
| `models` | Real pretrained-model inference | `tests/test_perception_real_models.py` (real pinned pipeline and real ROS action with local weights); foundation smoke `scripts/smoke/smoke_05_foundation_models.py` and local LLM smoke 07; real-model local planning validation via `scripts/validation/planning_ros_validation.py` (not CI) |
| `gpu` | Opt-in GPU tests | None implemented in the current baseline; opt-in only |
| `slow` | Prolonged tests (opt-in) | None in the current baseline |
| `mock` | Tests using mocks/fakes | Rendering-worker queue unit test uses a fake renderer |

## 2. Commands

```bash
source scripts/env.sh

# Formatting and lint
ruff check .
ruff format --check .

# Root suites (run after colcon build where ROS actions/services are launched)
pytest -m unit tests
pytest -m architecture tests/architecture
pytest -m "sim and not render" tests
pytest -m render tests
pytest -m "integration and not render" tests
pytest -m integration tests

# ROS 2 packages and interfaces
colcon build --symlink-install
colcon test
colcon test-result --verbose

# Tiered runner
./scripts/run_tests.sh --tier unit
./scripts/run_tests.sh --tier architecture
./scripts/run_tests.sh --tier integration
./scripts/run_tests.sh --tier sim
./scripts/run_tests.sh --tier models
./scripts/run_tests.sh --tier all

# Simulation validation tooling (local evidence under gitignored artifacts/)
python3 scripts/measure_sim_performance.py
python3 scripts/generate_simulation_demos.py
python3 scripts/validate_grasp_physics.py --category cube --seeds 1001,1002,1003,1004,1005 \
  --mode direct --attempt-type calibration --batch-size 5
python3 scripts/validate_grasp_physics.py --category cube --start 1021 --count 20 \
  --mode ros --attempt-type final --batch-size 5 --rtf 1.0

# Perception unit/ROS/real-model and validation tooling (artifacts/perception/)
pytest -m unit tests/test_perception_*.py tests/test_eval_perception_metrics.py
pytest -m integration tests/test_ros_perception_integration.py
pytest -m models tests/test_perception_real_models.py
python3 scripts/validation/perception_validation.py manifest
python3 scripts/validation/perception_validation.py freeze
python3 scripts/validation/perception_validation.py run-ros-free --split calibration --max-scenes 2
python3 scripts/validation/perception_validation.py run-ros --split final --max-scenes 4
python3 scripts/validation/perception_validation.py summarize --split final --mode ros
python3 scripts/validation/perception_equivalence_check.py --max-scenes 1
python3 scripts/validation/perception_targeted_validation.py --max-requests 2
python3 scripts/validation/perception_safety_validation.py
python3 scripts/generate_perception_demos.py

# Motion-planning quantitative validation and demonstrations (artifacts/motion_planning/)
python3 scripts/validation/motion_planning_validation.py manifest-a
python3 scripts/validation/motion_planning_validation.py manifest-b
python3 scripts/validation/motion_planning_validation.py freeze
python3 scripts/validation/motion_planning_validation.py ik
python3 scripts/validation/motion_planning_validation.py planning
python3 scripts/validation/motion_planning_validation.py resources
python3 scripts/validation/motion_planning_validation.py execute --experiment A --max-episodes 5
python3 scripts/validation/motion_planning_validation.py execute --experiment B --max-episodes 5
python3 scripts/validation/motion_planning_validation.py summarize-execution --experiment A
python3 scripts/validation/motion_planning_validation.py summarize-execution --experiment B
python3 scripts/validation/motion_planning_validation.py carried
python3 scripts/validation/motion_planning_validation.py safety
python3 scripts/generate_motion_demos.py

# Scene-understanding validation and demonstrations (artifacts/scene_understanding/)
pytest -m unit tests/test_scene_*.py tests/test_eval_scene_metrics.py
pytest -m integration tests/test_ros_scene_integration.py
python3 scripts/validation/scene_validation.py manifest
python3 scripts/validation/scene_validation.py freeze
python3 scripts/validation/scene_validation.py evaluate-offline --split calibration
python3 scripts/validation/scene_validation.py evaluate-offline --split final --max-scenes 4 --save-cloud-seeds 1014
python3 scripts/validation/scene_validation.py summarize --split final
python3 scripts/validation/scene_tracking_validation.py
python3 scripts/validation/scene_motion_study.py
python3 scripts/validation/scene_live_validation.py --max-cases 4
python3 scripts/validation/scene_live_validation.py --tracking-sequence
python3 scripts/generate_scene_demos.py

# Manipulation-skill validation and demonstrations (artifacts/manipulation_skills/)
pytest -m unit tests/test_skills_core.py tests/test_scene_pipeline_tracking.py tests/test_scene_eligibility.py
pytest -m "sim and not render" tests/test_skills_physics.py
pytest -m "integration and not render" tests/test_ros_skills_integration.py tests/test_ros_scene_integration.py
python3 scripts/export_skill_catalog.py --check
python3 scripts/validation/skills_validation.py write-manifest
python3 scripts/validation/skills_validation.py run
python3 scripts/validation/skills_live_validation.py write-manifest
python3 scripts/validation/skills_live_validation.py run
python3 scripts/validation/skills_live_family_manifest.py write-manifest
python3 scripts/validation/skills_live_family_manifest.py verify-manifest
python3 scripts/validation/skills_live_family_runner.py list --family container_pick_place
python3 scripts/validation/skills_live_family_runner.py run --dry-run --family container_pick_place --max-episodes 3
python3 scripts/validation/skills_live_family_runner.py summary --json
python3 scripts/validation/skills_runtime_qualification.py preflight
python3 scripts/validation/skills_runtime_qualification.py faults
python3 scripts/validation/skills_runtime_qualification.py nominal --eval-mode privileged --seed 1009
python3 scripts/demo_skills.py --mode controlled --demo pick_place_container
python3 scripts/demo_skills.py --mode ros --demo pick_place_container --seed 1011 --recover-safety

# Behavior-tree executive tests and bounded live qualification (artifacts/executive/)
pytest -m unit tests/test_executive_core.py tests/test_eval_fault_injection.py
pytest -m architecture tests/architecture/test_executive_boundaries.py
pytest -m "integration and not render" tests/test_ros_executive_integration.py
pytest -m "integration and not render" tests/test_sim_privileged_runtime.py
python3 scripts/validation/executive_qualification.py preflight
python3 scripts/validation/executive_qualification.py list-cases
python3 scripts/validation/executive_qualification.py nominal --case nominal_pick_place_container
python3 scripts/validation/executive_qualification.py fault --case invalid_llm_plan
python3 scripts/validation/executive_qualification.py summarize

# Local symbolic-planning validation and demonstrations (artifacts/task_planning/)
pytest -m unit tests/test_task_planning_core.py tests/test_task_planning_eval_metrics.py
pytest -m architecture tests/architecture/test_task_planning_boundaries.py
pytest -m "integration and not render" tests/test_ros_task_planning_integration.py
python3 scripts/validation/planning_validation.py verify-manifest
python3 scripts/validation/planning_validation.py run --split calibration --model qwen2.5:1.5b-instruct --expected-digest 65ec06548149b04c096a120e4a6da9d4017ea809c91734ea5631e89f96ddc57b --keep-alive 10m --unload
python3 scripts/validation/planning_validation.py run --split final --model qwen2.5:1.5b-instruct --expected-digest 65ec06548149b04c096a120e4a6da9d4017ea809c91734ea5631e89f96ddc57b --keep-alive 10m --unload
python3 scripts/validation/planning_validation.py run --split final --model qwen3:1.7b --expected-digest 8f68893c685c3ddff2aa3fffce2aa60a30bb2da65ca488b61fff134a4d1730e7 --keep-alive 10m --unload
python3 scripts/validation/planning_validation.py summarize --model qwen2.5:1.5b-instruct --split final
python3 scripts/validation/planning_ros_validation.py
python3 scripts/generate_planning_demos.py
```

`scripts/validate_grasp_physics.py` in ROS mode launches `sim_node` with
`eval_mode:=true` itself unless `--attach` is passed; it runs at most five
episodes per batch by default, writes each episode immediately, and supports
`--run-id`/`--resume` to continue interrupted runs without overwriting evidence.
`scripts/validation/skills_validation.py` runs the disclosed controlled physical
fixture (80 frozen development-seed episodes across pick/place-container,
relative placement, two-block stack, three-block stack, marked-region push, and
low-effort slip stress) with preserved per-episode cases/attempts and a frozen
manifest. The live-family manifest/runner and runtime-qualification tools cover
the sustained perception-driven validation and bounded runtime checks. `scripts/validation/skills_live_validation.py` runs the fresh
perception-driven ROS pilot through `skills.launch.py` with real local models,
`eval_mode=false`, runtime privileged-interface audits, and explicit operator
safety-recovery logging. `scripts/validation/skills_live_family_manifest.py`
writes/verifies the frozen full-family live-validation manifest with software
fingerprints and archive-on-refreeze; `skills_live_family_runner.py` selects,
resumes, retries, and accounts for bounded fresh-stack episodes with
evaluator-only snapshots, trace sampling, and strict targeted post-observation
gating; `skills_runtime_qualification.py` runs resource preflight, bounded
nominal qualification, focused cancellation/e-stop/explicit-reset/stale-fault
tests; `skills_live_stream_monitor.py` records stream/TF/camera/safety gaps.
The final frozen full-family manifest hash is
`a306bdac0d08fdebb79133daf2a5497a68ae17c20101850bbd4076836e901c80`
(prior `c2fff05b…` and `5d53cfe5…` archived in `manifest_history.jsonl`); all
config/runtime/script fingerprint checks pass and the full 80-episode cohort
remains unexecuted. Bounded runtime qualification evidence (seed 1009) passed:
pick/place `SUCCESS` + independent physical checks all true in 516.31 s, zero
rendering failures/contact faults, final `NOMINAL`; one pre-manipulation
startup host-pause stale latch recovered by explicit reset in 0.377 s; focused
cancellation, deliberate e-stop + explicit reset, and genuine stale-stream
monitor-fault tests all passed. Evidence:
`artifacts/manipulation_skills/reliability_audit/qualification/`.
`scripts/demo_skills.py` is the lightweight developer
harness (controlled fixture or full ROS stack) for single-skill debugging.

`scripts/validation/motion_planning_validation.py` is the resumable validation
runner. `execute` accepts `--experiment A|B`, `--max-episodes` (default 5),
`--run-dir`, and `--case-ids`; repeated invocations automatically continue by
skipping already-written episode files; evidence is written per episode under
`artifacts/motion_planning/execution/<experiment>/<run_dir>/` and per-batch
summaries preserve any failures. The `freeze` phase records case-manifest and
configuration hashes before final cohorts (`config/motion.yaml` hash
`2dc83decc4ff3fa4cce035e46c33442db1692f579219a73c938ff796450852d6`);
later phases verify these hashes. Development seeds only (1001–1060) are used;
held-out autonomous benchmark seeds (9001–9100) are untouched. Failed earlier
planning/execution attempts are preserved under
`artifacts/motion_planning/results/attempts/` and
`artifacts/motion_planning/execution/attempts/`.

`scripts/validation/scene_validation.py` is the resumable offline scene runner:
`manifest` builds frozen calibration/final scene manifests from genuine recorded
perception artifacts (with provenance verified against settled simulator
state), `freeze` records configuration/manifest hashes, `evaluate-offline`
reconstructs graphs from recorded synchronized observations and independently
evaluates localization/geometry/relations/unknown obstacles (preserving earlier
attempts, optionally saving genuine point clouds), and `summarize` aggregates
metrics. Recorded-observation graphs are explicitly labeled
`source_mode="offline_artifact_replay"` and rejected as authoritative live
planning scenes. `scene_live_validation.py` is the resumable bounded-batch live
ROS runner (`--max-cases`, `--case-seeds`, `--retry-failed`, `--force`) that runs
fresh real-model perception through `scene_node` and executes collision-aware
motion on development seeds with `eval_mode=false`; `--tracking-sequence` runs
three genuine consecutive live updates for persistent-ID tracking and safety
concurrency. `scene_motion_study.py` performs isolated offline planning studies
on genuine reconstructed graphs; `scene_tracking_validation.py` runs
deterministic synthetic tracking fixtures.

## 3. Test tiers and CI coverage

| Tier / check | GitHub Actions CI | Local validation | Requirements |
| --- | --- | --- | --- |
| Ruff check + format check | Yes | Yes | Project venv |
| Unit tests (`pytest -m unit`) | Yes | Yes | Project venv |
| Architecture checks (`pytest -m architecture`) | Yes (also in unit) | Yes | Project venv |
| ROS interface generation + 10-package `colcon build` | Yes | Yes | ROS 2 Jazzy, project venv |
| `colcon test` + `colcon test-result` | Yes | Yes | ROS 2 Jazzy, built workspace |
| Non-rendering integration tests (`-m "integration and not render"`) | Yes | Yes | Built workspace, `env.sh`; launches `sim_node` with camera_rate=0; includes motion services, real planned execution, cancellation/e-stop/reset, and monitor-injected e-stop tests |
| Headless non-rendering simulation tests (`-m "sim and not render"`) | Yes | Yes | Menagerie assets fetch, MuJoCo; no display/EGL context created |
| Rendering/calibration/ROS RGB-D tests (`-m render`) | No (keeps CI lightweight; requires EGL runtime) | Yes | Assets, EGL (`llvmpipe` locally), PIL/NumPy; includes concurrent planning/rendering safety responsiveness |
| Motion component validation scripts (IK/planning/execution/carried/safety/resources/demos) | No (long-running simulation/validation is local) | Yes | Assets, built workspace, EGL only for demos/render responsiveness |
| Controller-compatibility grasp regression (representative cube + cylinder) | No | Yes | Assets, built workspace, ROS action/service path |
| Headless Mink IK smoke (03) | Yes | Yes | Menagerie assets fetch, no display |
| OMPL / py_trees / time-param smoke (04, 08, 09) | Yes | Yes | Project venv |
| MuJoCo RGB-D render smoke (02) | No | Yes | Assets, EGL |
| Open3D RGB-D reconstruction smoke (06) | No | Yes | Assets, EGL, Open3D |
| Real HF models smoke (05) | No (no model weight downloads in CI) | Yes | Pinned HF snapshots, CPU PyTorch, ~2.5 GiB peak RSS |
| Ollama local LLM smoke (07) | No | Yes | User-local Ollama server + `qwen3:1.7b` |
| Symbolic-planning frozen evaluation/model comparison (calibration + final 46 cases, 2 compact models) | No (long-running local CPU inference) | Yes | User-local Ollama server, selected/comparison model digests, frozen manifest |
| Symbolic-planning real-model ROS action validation | No | Yes | Local Ollama server, built workspace, isolated ROS domain; `scripts/validation/planning_ros_validation.py` |
| Executive deterministic/boundary/mock-ROS tests | Yes (unit/architecture/mock integration; except model/full-stack tests) | Yes | Built workspace, `env.sh`; tests under `tests/test_executive_core.py`, `tests/test_eval_fault_injection.py`, `tests/architecture/test_executive_boundaries.py`, `tests/test_ros_executive_integration.py` |
| Executive bounded genuine live qualification (nominal real-model and evaluation-only fault scenarios) | No (long-running local CPU inference/perception/host-resource bounded) | Yes | Local Ollama server with selected model, pinned perception weights, built workspace, isolated ROS domain; `scripts/validation/executive_qualification.py` |
| Contact-physics validation fixture (direct and ROS) | Fixture smoke only via non-rendering sim tests | Full calibration/final runs locally | Assets, MuJoCo, Mink, `sim_node` |
| GPU tests | No | NOT RUN (optional) | GPU + CUDA wheels + telemetry |

CI workflow: `.github/workflows/ci.yml` on official `ros:jazzy-ros-base`
container, `ubuntu-24.04` runner, CPU-only, 45-minute timeout, no secrets, no
model weight downloads. The container installs the headless graphics runtime
libraries (`libegl1`, `libgl1`, `libx11-6`, `libudev1`, `libusb-1.0-0`) and the
standard ROS 2 Jazzy simulation interface packages (`control_msgs`,
`diagnostic_msgs`, `tf2_ros`, `tf2_msgs`) needed by `sim_node`. It runs pinned
asset fetch **before** unit tests, `scripts/setup_env.sh`, lint/format, unit and
architecture tests (including motion/perception/scene/manipulation-skill/
symbolic-planning unit/isolation tests), `colcon build`, `colcon test`,
`colcon test-result`, non-rendering integration tests (including motion ROS
integration, scene ROS mock integration and symbolic-planning mock action
tests), headless non-rendering simulation tests, and
lightweight Mink/OMPL/py_trees/TOPPRA smoke tests. Remote CI status for the
current commit is verified on `main` before reporting completion.

## 4. Verified local results

| Check | Result | Details |
| --- | --- | --- |
| `ruff check .` | PASS | `All checks passed!` |
| `ruff format --check .` | PASS | `295 files already formatted` |
| `pytest -m unit tests` | PASS | **521 passed** (75 deselected, 11 warnings, 45.75 s final clean v0.1.0 run; includes documentation-link/media/history hygiene tests, process-renderer configuration validation and existing suite coverage) |
| `pytest -m architecture tests/architecture` | PASS | **50 passed** (12.32 s; includes process-isolated renderer boundary/default/immutable-input checks plus existing privileged/ownership/isolation checks) |
| `pytest -m "sim and not render" tests` | PASS | **16 passed** (52.00 s) |
| `pytest -m render tests` | PASS | **12 passed** (48.59 s; local headless EGL; includes isolated process startup/equivalence/GIL-isolation/affinity/env/reload/crash tests and ROS crash-isolation/explicit-reset recovery) |
| `pytest -m "integration and not render and not models" tests` | PASS | **45 passed** (222.23 s) |
| Full-system Smoke 12 execution (`full_system_instruction_smoke_v1`, executed manifest hash `b4395f69…` archived) | EXECUTED / HOST-STALL-LIMITED | 12/12 scheduled episodes attempted; 18 preserved attempts (12 first + 6 one-time pre-instruction retries); 12/12 terminal records; outcomes `success=1` (seed 1002 pre-existing `left_of` independent relation vs autonomous `PERCEPTION_NEEDED`/0 steps), `failed=7`, `error=3`, `safety_stopped=1`; 0 safe_termination/timeout/cancelled/interrupted/not_run; 6/12 instruction submissions; 0 skill executions, 0 contact faults, 0 operator resets; 10 primary `HOST_SCHEDULING_STALL` episodes; max host gap 4.7431 s; see BENCHMARKS.md section 18 and `artifacts/benchmarks/` |
| Corrected Smoke v2 protocol/runtime execution (`full_system_instruction_smoke_v2`, preserved executed hash `0929837f…` archived; current refrozen hash `e4c7ebd6…` not executed under process-isolated rendering; pre-final attempt under archived corrected-protocol hash `5cd763e5…`) | BLOCKED/PARTIAL — host-stall-dominated | Static protocol validator passes corrected v2 (zero errors; preserved v1 fails 87 findings); the bounded run under preserved executed manifest `0929837f…` attempted seeds 1001–1003 (first attempts only, 0 retries) and stopped per bounded host-stall rule after three consecutive episodes with primary `HOST_SCHEDULING_STALL` or host-pause monitor latches. Seeds 1001/1002: readiness `joint_state_stale` latches from host scheduling gaps (scheduler max 2.0009 s / 0.8203 s; no instruction submitted). Seed 1003: readiness nominal, instruction submitted, initial observation attempt 1 failed `MISSING_OBSERVATION` after host stalls; monitor latched `ESTOP` on `clock_stall` + `joint_state_stale` 2.515 s; scheduler max gap 3.1063 s; supervisor sent graceful CLI cancellation, CLI `CANCELLED`/`CANCEL_GRACE_EXPIRED` at 617.087 s, clean launch shutdown rc 0, no invalid-context traceback; final safety `ESTOP`. Outcome categories: 3 `infrastructure_interruption`, 9 `not_run`, 0 task success/failure, 0 skills/contact faults/operator resets; first/retry category accounting verified. Exact remaining first attempts: seeds 1004–1012 (9); seeds 1001/1002 error retry-eligible under manifest policy later. Evidence preserved under `artifacts/benchmarks/runs/0929837f…/` and `runs/5cd763e5…/`; later process-isolated rendering changes were refrozen with zero semantic field diff (`e4c7ebd6…`, not executed; host gate BLOCKED, Section 19.5). All larger suites/held-out remain **NOT RUN**. |
| Host-conditioned runtime diagnostics / stabilization gate | FAILED / BLOCKED | Objective fixes verified with new unit tests (post-read `/proc` CPU sampler timing; `llama-server` placement matching; `TOKENIZERS_PARALLELISM=false` 1→9 vs 1→1 tokenizer threads; harness/CLI affinity off safety CPU; supervisor script-hash metadata). Development diagnostic launches (no benchmark attempts consumed) found host RAM 0.8–1.2 GB at idle dropping to 18 MB at startup (99% host physical load, CPU 100%), real-model warmup canary stalls max 2.9584 s across all CPUs, startup stream gaps `/clock` 3.0531 s, `/joint_states` 3.1151 s, `/tf` 3.1637 s, 2.911 s `sim_node` control-step slow phase while independent canaries ≤0.3444 s, monitor `joint_state_stale` 1.170 s FAULT/ESTOP, CLI exit 5 before instruction submission, no perception/skills, shutdown rc 0, no leftovers. Offline render probe showed in-thread `CameraRenderer` construction can hold the Python GIL 0.56–1.26 s; process-isolated rendering was implemented and verified offline/ROS tests below. The manifest set was refrozen with zero semantic field diff (previous software `f91742d5…`, config `148b8e4b…`, Smoke v2 `39998020…`; archived executed `0929837f…` preserved). All larger suites/held-out **NOT RUN**. |
| `pytest -m models tests/test_perception_real_models.py` | PASS | **2 passed** in 153.28 s (real pinned pipeline + real ROS action; local verified snapshots; 1 expected SAM model-type warning) |
| `colcon build --symlink-install` | PASS | **10 packages finished** in 75 s; installed configs/scenarios/launch resources current |
| `colcon test` + `colcon test-result --verbose` | PASS | **22 tests, 0 errors, 0 failures, 0 skipped** (10 packages, 47.2 s) |
| Unified startup audit (`system_qualification.py startup-audit`) | PASS | Default `eval_mode=false`, development seed 1013: all nine nodes present, `/system/ready` true (20.4 s from preflight start including 5 s scheduler canary), safety/monitor `NOMINAL`, zero privileged services/topics, zero autonomous privileged clients, clean shutdown, zero remaining autonomy processes; 27.2 s total wall |
| Bounded end-to-end live instruction qualification (`system_qualification.py run-qualification`) | PASS — COMPLETE | Development seed 1012, `basic_pick_place`, real local `qwen2.5:1.5b-instruct`, `eval_mode=false`, manifest hash `03a55da6…`, 461.5 s episode / 404.9 s CLI. Autonomous `SUCCESS` with verified fresh `inside` goal; independent fresh public scene-graph evaluation passed (`privileged_ground_truth_used=false`, footprint/floor/inside checks); final safety `NOMINAL`, zero contact faults, trace + `/bt/snapshot`, runtime boundary clean, clean shutdown, zero operator resets. Prior attempts preserved (two startup host-pause timeouts and one safe host-pause `ESTOPPED` stop); one noisy preflight window blocked without launching |
| Scene/perception/skill/planning/executive-focused tests | PASS | Included in unit/architecture/integration totals above (scene geometry/tracking/eligibility/collision, skill core, scene/skill/planning ROS mock integration, executive core/fault-injection/mock-ROS integration, planning core/evaluator/boundary tests) |
| Full root pytest (`pytest tests`, collected once) | NOT RUN as one final invocation | Selected final suites were run separately and overlap; no full-system benchmark claim |
| Controller-compatible grasp regression | PASS | Representative ROS episodes after controller change: cube seed 1021 lift `0.1503 m`, cylinder seed 1041 lift `0.1475 m`, both `SUCCESS` under `artifacts/simulation/grasp_validation/controller_compat/` |
| `./scripts/setup_env.sh` idempotent re-run | PASS | Existing pinned packages satisfied; no global installs |
| Environment audit | PASS | WSL2 Ubuntu 24.04.4, Python 3.12.3, ROS Jazzy, NumPy 1.26.4, EGL headless rendering, CPU thermal telemetry unavailable |
| Local symbolic-planning validation (calibration + frozen 46-case/20-family comparison + real-model ROS) | PASS | calibration 8/8 both models; frozen manifest `cabcfefe…`: selected `qwen2.5:1.5b-instruct` 43/46 (93.5%), comparison `qwen3:1.7b` 46/46 (100.0%); real-model ROS validation 10/10 checks passed |

Do not sum overlapping selections (architecture tests are also part of `unit`;
`render` tests are also part of `sim` and `integration`) to produce a larger
total. `pytest tests` (no marker filter) runs all non-overlapping collected tests
once; the selected final suites above were verified separately and the saved
local logs/evidence remain under gitignored `artifacts/`.

On the CPU-only host, full-suite integration reruns under host scheduling
pauses required test synchronization hardening without weakening assertions or
product thresholds: reset-during-motion classification returns `RESET` after
immediate cancellation/bounded reset-result wait even when the blocking reset
window transiently makes safety status unavailable; the reset test records
monitor stale latches and requires an explicit operator safety reset before
continuing; the monitor-injection test stabilizes a synthetic stream that can
be delayed past startup grace and still asserts its 1.5 s estop latency; and
skill-server tests keep their motion-result assertions (a host-pause stale
safety-stream cancellation passed on individual rerun and in the final full
suite). The current change-set integration rerun passed all 45 tests together
(249.81 s); earlier component failure logs and preserved attempt/recovery
evidence remain in local gitignored artifacts.
During the first executive change-set integration run, two failures occurred:
`test_eval_fault_service_gated_and_applies_physical_faults` exposed a missing
node spin in `SimFaultInjectionClient.call` (fixed by adding the same optional
spin behavior as `GroundTruthClient`, rebuilt and re-tested alone and in the
clean full-suite rerun), while
`test_trigger_estop_guard_rejects_request_older_than_newer_safety_reset`
timed out collecting diagnostics under a host scheduling pause and passed on
isolated and clean full-suite reruns. A subsequent CI run exposed intermittent
Fast DDS goal-response timeouts after repeated `rclpy.init()`/`rclpy.shutdown()`
cycles across executive/planning test harnesses; the harness teardown now keeps
one shared `rclpy` context per pytest process while still destroying nodes,
servers and subprocesses. Combined reproducer (12 tests) and the final full
45-test integration rerun passed (249.81 s). No thresholds or assertions were
weakened. The executive bounded live qualification result is summarized below.

## 5. Simulation, calibration, and validation results

### RGB-D geometric calibration

Measured with the real configured camera (`640x480`, `fovy=45°`) and the
calibration board scene; evidence:
`artifacts/simulation/measurements/camera_calibration.json`.

| Metric | Measured |
| --- | --- |
| Intrinsics | `fx=fy=579.4112549695428`, `cx=319.5`, `cy=239.5` |
| Max analytical calibration error (configured geometry/TF) | `2.12e-13 mm` |
| Max rendered depth error at pixel centers | `0.000124 mm` |
| Max pixel quantization error | `1.504 mm` |
| Max total noise-free back-projection error | **`1.504 mm`** (target ≤ 2 mm) |
| RGB–depth marker alignment | 1716 sampled marker pixels all back-project inside known 6×6×5 cm box bounds |
| Metric depth semantics | Rendered plane at 0.99 m has constant z-depth ≈ 0.990 m; background beyond 5 m maps to invalid 0.0 |

### Controlled contact-physics validation

Frozen thresholds (`config/validation.yaml`, config hash recorded in
`artifacts/simulation/grasp_validation/thresholds_frozen.json`): minimum actual
lift 0.10 m (commanded 0.15 m), hold 1.0 s sim, max object–gripper relative
displacement 0.02 m, ≥1 gripper–object contact with summed normal force ≥0.5 N,
nominal safety throughout, arm final error ≤0.03 rad, post-episode reset.

| Run | Seeds | Mode | Attempts | Successes | Rate | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| Calibration cube | 1001–1005 | direct fixture | 5 | 5 | 100% | lift 0.1495–0.1504 m |
| Calibration cylinder | 1001–1005 | direct fixture | 5 | 5 | 100% | lift 0.1464–0.1474 m |
| Final cube | 1021–1040 | genuine ROS actions/services | 20 | 20 | 100% | lift 0.1496–0.1506 m; rel max 0.0008 m; final err max 0.019 rad |
| Final cylinder | 1041–1060 | genuine ROS actions/services | 20 | 20 | 100% | lift 0.1468–0.1485 m; rel max 0.0032 m; final err max 0.018 rad |

All final attempts preserved evidence under
`artifacts/simulation/grasp_validation/final/`; calibration and earlier
exploratory attempts remain separately under
`artifacts/simulation/grasp_validation/calibration/` and
`artifacts/simulation/explore/`. No final attempts failed; no attempts were
discarded or replaced. The fixture is explicitly disclosed as controlled
ground-truth validation, not autonomous perception-guided manipulation.

### Simulation and controller measurements

Evidence: `artifacts/simulation/measurements/simulation_performance.json` and
`artifacts/simulation/demos/`. Measured locally on CPU-only WSL2 host (Mesa
`llvmpipe`; CPU temperature telemetry unavailable; GPU unused):

| Measurement | Value |
| --- | --- |
| Physics timestep / control period | 0.002 s / 0.01 s sim |
| Direct physics stepping (no rendering) | 7,800–10,920 steps/s; 15.6–21.8× unthrottled real-time factor across runs |
| ROS node wall control frequency (rtf=1) | 99.48 Hz (camera off), 99.35 Hz (1 Hz 640×480), 99.50 Hz (2 Hz 320×240) |
| Real-time factor achieved (6 s windows) | 1.000 (camera off), 0.974 (1 Hz 640×480), 0.963 (2 Hz 320×240) |
| Control jitter mean / max | 0.031 / 0.257 ms (camera off); 0.245 / 4.25 ms (1 Hz 640×480); 0.300 / 4.57 ms (2 Hz 320×240) |
| Offscreen render 640×480 | RGB 151.98 ms mean (124.3–203.4 ms); depth 16.86 ms mean (12.1–23.8 ms); combined 170.92 ms mean |
| Camera publication achieved | 1.00 Hz at 640×480 (1 Hz requested); 1.98 Hz at 320×240 (2 Hz requested); 0 render failures; queue depth ≤1 |
| Observation age (1 Hz 640×480) | 0.20 s sim / 0.204 s wall |
| E-stop latency | 12.7–14.0 ms with camera active; 12.8 ms camera off |
| Cancellation latency | 19.4–20.2 ms with camera active; 15.1 ms camera off |
| Trajectory action demonstration | RMSE 0.00233 rad; max error 0.00558 rad; final error 0.00482 rad; duration 2.49 s sim / 2.52 s wall; succeeded |
| Empty gripper close 0.08→0.0 m | 0.35 s sim; final width 0.00274 m; width error 0.00274 m; reached goal |
| Intermediate gripper 0.04 m | 0.28 s sim; final width 0.03729 m; width error 0.00271 m; reached goal |
| Cube contact stall | width 0.04995 m; effort ~2.50 N; stalled=true; reached_goal=false |
| `sim_node` CPU / RSS | 21–139% of one core depending on camera rendering; 414–633 MiB RSS |
| Direct simulation peak RSS | ~324 MiB |

### Motion-planning and control component validation

Evidence: `artifacts/motion_planning/`. Frozen manifests and config hashes were
created before final cohorts; development seeds 1001–1060 only; held-out seeds
9001–9100 untouched. All reported denominators include final frozen cases;
earlier failed attempts remain under `results/attempts/` and
`execution/attempts/`.

#### Inverse kinematics

`results/ik.json`: 40 reachable poses generated by independent FK from known
valid configurations; frozen tolerances `0.001 m` / `0.01 rad`; deterministic
multi-restart count mean/median/max `4.0 / 4.0 / 4` (every request returned 4
evaluated candidate records).

| Metric | Result |
| --- | --- |
| Requests / valid solutions / rate | 40 / 40 / **100%** |
| Position residual (m) | max `8.09e-5`, mean `3.00e-5`, median `2.85e-5`, p95 `6.08e-5` |
| Orientation residual (rad) | max `3.68e-5`, mean `7.46e-6`, median `4.41e-6`, p95 `2.28e-5` |
| Latency (s) | mean `0.0288`, median `0.0268`, p95 `0.0415`, max `0.0538`, min `0.0190` |
| Failure probes | All 6 rejected with expected typed reasons: invalid frame → `INVALID_FRAME`; invalid seed shape/nonfinite → `INVALID_SEED`; unreachable → `UNREACHABLE`; timeout → `TIMEOUT`; collision-invalid → `COLLISION_INVALID` |

#### Planning, direct comparison, timing, and execution

| Cohort / experiment | Frozen cases | Planning success | Timing success | Planning latency mean/median/p95/max (s) | Timing latency mean/max (s) | Path length mean (rad) | Waypoints mean/max | Validity checks mean | Min sampled clearance (m) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A obstacle-free (`planning_a.json`) | 50 | **50/50** (100%) | **50/50** | 0.138 / 0.109 / 0.176 / 1.362 | 0.156 / 0.491 | 1.195 | 2.0 / 2 | 357.6 | min 0.01592 |
| B obstacle (`planning_b.json`) | 50 | **50/50** (100%) | **50/50** | 0.317 / 0.337 / 0.456 / 0.489 | 0.253 / 0.619 | 1.577 | 3.02 / 4 | 977.9 | min 0.01536 |

Both cohorts: 0 timeouts, 0 invalid-input/failure reasons, 0 timing failures,
0 limit violations. Path-length maxima: A `1.724 rad`, B `2.718 rad`; RRT planning
latency for failed requests is not applicable (0 failures). Experiment C paired
comparison on identical obstacle cases: both succeed 0, both fail 0, direct-only
succeeds 0, **RRT-only succeeds 50/50**; direct baseline failures: 50/50
`INVALID_PATH` (intermediate obstacle collision). Direct-interpolation backend
metrics on the same frozen cases/config/scene/margins/resolution:
obstacle-free A **50/50** success (latency mean `0.0397 s`, median `0.0352 s`,
p95 `0.0641 s`, max `0.0910 s`; path length mean `1.195 rad`; 2 waypoints;
validity checks mean `82.2`), demonstrating an equivalent baseline that is not
sabotaged; obstacle B **0/50** (all `INVALID_PATH`; latency mean `0.0105 s`,
median `0.0101 s`, p95 `0.0166 s`, max `0.0518 s`; 0 timeouts).

Timed trajectory summary (`results/timing.json`, 100/100 plans):
duration mean `1.762 s` (median `1.444`, p95 `3.289`, max `6.785`); controller
reference max velocity mean `0.953` / max `1.240 rad/s`; max acceleration mean
`2.993` / max `4.961 rad/s²`; 0 limit violations; 100/100 post-timing collision
and controller-reference validations valid; conservative controller time scale
mean `2.423`, median `2.210`, max `4.760`; timing latency mean `0.204 s`, max
`0.619 s`.

Actual ROS controller execution (genuine `FollowJointTrajectory` actions; setup
and frozen final path revalidated/re-timed against fresh scene/reset state):

| Execution cohort | Success | Failure reasons | Unintended contacts / collision events / safety escalations | Final error mean/max (rad) | Tracking RMSE mean/max (rad) | Max sampled error mean/max (rad) | Sim duration mean/max (s) | Wall duration mean/max (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A obstacle-free (`execution_a.json`) | **50/50** | none | 0 / 0 / 0 | 0.00815 / 0.01503 | 0.01858 / 0.02375 | 0.05523 / 0.06845 | 1.916 / 2.470 | 1.927 / 2.476 |
| B obstacle (`execution_b.json`) | **50/50** | none | 0 / 0 / 0 | 0.00808 / 0.01559 | 0.01416 / 0.01962 | 0.04434 / 0.06765 | 2.917 / 6.920 | 2.928 / 6.949 |

Cancellation count in final A/B cohorts: 0; timeout count: 0. Planning success
and physical execution success are reported separately; all successful final
RRT-Connect plans received genuine controller execution validation.

#### Carried-object clearance and physical transport

`results/carried.json` controlled fixture (seed 1051; explicit estimated carried
geometry, disclosed as non-perception): robot-only direct path **valid**;
same carried direct path **invalid** (`carried-obstacle_0` intermediate collision,
clearance `0.0052 m`); carried RRT-Connect successful (3 waypoints, path length
`0.997`, planning `1.398 s`, min sampled clearance `0.01044 m`); TOPPRA timed
`1.443 s` (time scale `2.243`, post-validation valid); real physical grasp and
carried transport around obstacle `SUCCEEDED` (`1.48 s` sim, final error
`0.0068 rad`, max tracking error `0.0601 rad`, RMSE `0.0176 rad`); object
displacement `0.2273 m`, lift `0.1527 m`, relative displacement change
`0.00277 m`, unintended contacts **0**, gripper-object contacts 21 (force sum
`2.49 N`), final safety `NOMINAL`.

#### Safety, cancellation, and independent monitor

`results/safety.json` (controlled ROS integration fixture; not hardware safety
certification):

| Check | Measured result / outcome |
| --- | --- |
| Planned-motion cancellation | `CANCELLED`; end-to-end worker latency `0.047 s`, reported client latency `0.021 s` |
| E-stop during planned motion | `ESTOPPED`; service-to-result `0.033 s`, service response `0.011 s`; explicit reset success; new motion rejected while latched with `ESTOPPED` |
| Stale start | Initial execution `SUCCEEDED`; repeated execution `STALE_START` (state differs by `0.097 rad` > `0.020 rad` tolerance) |
| Stale planning scene | `SCENE_CHANGED` (planned version 2 vs current 1) |
| Reset invalidation | `RESET`; reset response success; post-reset safety `NOMINAL` |
| Planning timeout | Typed `TIMEOUT` failure from ROS service (message: deadline exceeded before goal candidate) |
| Independent monitor injection | Injected synthetic joint-limit violation (joint 4 = 3.5 rad) → `ESTOPPED`; actual simulator `ESTOP` `0.099 s` after injection; monitor request/response 1/1; response latency `3.4 ms`; detection-to-request `0.0 s` (immediate condition observed and sent on same evaluation tick); false-positive requests during nominal observation **0**; nominal monitor status before injection `NOMINAL` |
| Stale/unavailable state stream | Synthetic stream stopped while `/clock` continued → `ESTOP` `0.697 s` after stop; active condition `joint_state_stale`; monitor status `ESTOP`; explicit safety reset success |
| Concurrent planning + rendering | Cancellation `CANCELLED` in `0.066 s`; concurrent planning succeeded; 15 camera frames published; render latency `244 ms`; achieved RTF `0.883`; final safety `NOMINAL` |

The monitor reports synthetic injection as a controlled fixture; no live joint
state was modified to manufacture the result. E-stop stopping behavior captures
the measured hold position and freezes gripper command, terminating the active
trajectory; client-result latency is distinguished from actual physical
stopping. Measured stop metrics: service-triggered e-stop terminated the active
trajectory after `0.06 s` sim (`0.10 s` sim for monitor injection) with the arm
held away from the interrupted planned endpoint (final error `0.20 rad` relative
to the unattained goal, as expected for abort); explicit reset restored
`NOMINAL` only after stopped/no-contact conditions were satisfied. Stop-response
latencies remain below the `0.5 s` budget at `rtf >= 1`; the stale-stream
escalation (`0.697 s`) includes the 0.5 s simulation-time stale threshold plus
0.15 s sustained policy and evaluation/e-stop round-trip, so it is above a
strict 0.5 s end-to-end interpretation rather than a stop-response violation.

#### Resource usage and lifecycle

`results/resources.json`: 10 isolated scene constructions mean `0.0934 s`
(median `0.0493 s`, max `0.2656 s`); 30 scene update operations (add/update/remove
per scene) mean `0.0786 s` (median `0.0504 s`, max `0.2565 s`); 30 repeated OMPL
plans 30/30 success, latency mean `0.396 s` (max `0.635 s`), process RSS changed
`507.988 → 508.004 MiB` (`+0.0156 MiB`), peak process RSS `536.6 MiB`; CPU
usage was not separately benchmarked (an instantaneous psutil sample recorded
`0.0%`, not a representative interval); CPU thermal telemetry `NOT MEASURED
(unavailable in WSL2)`; GPU temperature telemetry available (`58.9 °C` recorded)
but GPU untouched. Planning-scene validation scripts used bounded batches
(default max 5 full executions) with cooldowns; CPU-only.

### Foundation dependency validation (historical, preserved)

Earlier foundation validation remains valid for ROS/Python integration, MuJoCo
rendering, Mink IK (0.2701 mm), OMPL RRT-Connect, Grounding DINO Tiny + SAM 2.1
Hiera Tiny CPU inference, Open3D reconstruction, Ollama/Qwen3 structured output,
py_trees, and TOPPRA; details and historical timings are recorded in
`docs/SETUP.md` and the original smoke result scripts under
`scripts/smoke/`. They are dependency validations, not complete-system
benchmark results.

### Open-vocabulary perception validation

Evidence: `artifacts/perception/` (frozen manifest, calibration/final ROS and
ROS-free records, attempts, targeted, safety, equivalence, demos). Final
evaluation used frozen `config/perception.yaml` (config hash
`b2f4d214c3e7d24baf3611d6624eda54e50ee951ba3feaaee9578aff75061e8c`, frozen
hash `e4a8bfbb6c7b8f37f0b5d36ef6ae9a41b62701a2d712c41e094d884bfd9ae04d`),
development seeds only (held-out 9001–9100 untouched), and pinned local model
revisions. Calibration used separate development seeds; final scenes were not
used to tune thresholds.

#### Final 40-scene ROS action evaluation

All 40 scenes completed `SUCCESS` through genuine `/perception/detect` actions
against `sim_node` with `eval_mode=true`; evaluator masks were rendered from the
exact cached camera-frame snapshot (`stamp` + `reset_generation`) and all 40
frame-correspondence checks passed. Sample: 40 scenes, 264 visible ground-truth
instances, 409 final predictions.

| Metric | Result |
| --- | --- |
| Completion | **40/40 SUCCESS**, 0 failed final scenes |
| Core recall@IoU 0.5 | block_family **98.6%** (71/72); cube **100%** (54/54); rectangular_block **94.4%** (17/18); cylinder **88.6%** (39/44); container **97.5%** (39/40) |
| Detection matching | 222 TP, 187 FP, 42 FN; precision **54.3%**, recall **84.1%**, F1 **0.660** |
| Mask metrics | matched mask IoU mean **0.970**, median 0.984, p95 0.994, max 0.995 (222 pairs); end-to-end coverage@0.5 **83.3%** (220/264); end-to-end mean IoU 0.816; 0 empty-mask failures; 0 segmentation failures |
| Color metrics | conditional accuracy **97.3%** (216/222); 3 unknown/ambiguous (1.35%); end-to-end object+color **81.8%** (216/264) |
| Duplicates | raw duplicate rate 12.4% (32/258) → 0 final duplicates; 0 false suppressions; nested container/object retention 9/11 (81.8%) |
| Visibility | VISIBLE 88.3% (204/231); PARTIALLY_OCCLUDED 54.5% (18/33); no fully occluded/out-of-view eligible GT in final scenes |
| Per-category recall (selected) | tray 100% (16/16), cup 100% (8/8), apple 93.8% (15/16), marked_region 80.8% (21/26), elongated_fruit 75.0% (6/8), orange 43.8% (7/16), irregular_composite 0% (0/8), obstacle 0% (0/10) |
| Source breakdown | grounding_dino 201 TP (color accuracy 99.0%, mean mask IoU 0.982); classical_region 21 TP (color accuracy 81.0%, mean mask IoU 0.855) |
| Action wall latency | mean **55.70 s**, median 50.06 s, p95 86.24 s, max 119.71 s, min 29.53 s |
| Stage timings | detector mean 42.68 s (median 38.71, p95 70.28, max 72.40); segmenter mean 7.04 s (median 6.39, p95 11.28, max 11.82); color mean 0.10 s; region mean 0.18 s |
| Resources | worker ~2.0 GiB RSS with both models resident; CPU-only validated; GPU unused; CPU thermal telemetry unavailable in WSL2 |

**Capture retries and preserved failures:** 30/40 final scenes captured their
observation on the first attempt; 10 scenes required 1–3 evaluator capture
retries (15 retries total) before inference because the best-effort camera
bundle can complete in the evaluator client before the node commits its
synchronized bundle. These retries only re-captured an observation; no
inference was started for rejected captures. Twelve earlier runner attempts
(seeds 1012, 1014, 1016, 1018, 1019, 1020, 1022, 1023, 1039, 1049; some with
multiple attempts) are preserved under
`artifacts/perception/final/ros/attempts/`; they were evaluator race/timing
failures, not model failures. No final scene record failed, and no failed
attempt was deleted or replaced.

#### Targeted validation

Six predefined requests on final seeds 1011–1015 and 1050 (frozen config, real
models, evidence under `artifacts/perception/targeted/`) all completed
`SUCCESS`:

| Request | Queries | Outcome summary |
| --- | --- | --- |
| `targeted_1011_novel_absent_unsupported` | red cube; blue cylinder; yellow cylinder; purple elephant | 1 detection (correct red cube); blue cylinder missed; absent yellow cylinder and unsupported purple elephant produced no detections |
| `targeted_1012_targeted_and_ambiguous` | red cube; blue container; small cylinder; small cube | blue container correct; red cube incorrect detection; small cylinder correct but ambiguity false-negative; small cube 3 detections with true-positive ambiguity |
| `targeted_1013_fruit_and_block` | orange fruit; small green rectangular block | 2 detections each with one correct and one incorrect match; false-positive ambiguity observed for both |
| `targeted_1014_cup_and_irregular` | white cup; purple irregular object | white cup correct; purple irregular object missed |
| `targeted_1050_ambiguous_cubes` | small cube | 4 detections, 3 correct + 1 incorrect; true-positive ambiguity observed |
| `targeted_1015_long_batch` | 84 color × shape queries | 84/84 processed in **3** Grounding DINO batches; 2 final detections (blue container correct; green tray incorrect); 54.3 s |

These results are reported honestly, including misses, incorrect matches, and
ambiguity errors; targeted queries were not tuned after final freeze.

#### Concurrent safety and lifecycle validation

`artifacts/perception/safety/safety_validation.json` (real pinned-model
inference plus simulator, independent safety monitor, motion services, and a
separate synthetic-monitor fixture; all 12 checks passed):

- Motion execution (`3.01 s`, 48 feedback samples) and motion cancellation
  (`0.033 s` result latency) succeeded while inference remained active.
- E-stop during inference: service success in `0.023 s`, motion action abort
  result `0.024 s`, simulator and monitor `ESTOP`, physical hold velocity
  bounded below `0.1 rad/s` threshold (`0.024 s` stop latency, peak post-estop
  joint velocity `0.055 rad/s`).
- Independent synthetic-monitor injection → actual simulator `ESTOP` in
  `0.104 s` (1 request/response, `0.040 s` response latency, 0 false positives
  before injection), while inference remained active; explicit reset restored
  `NOMINAL`.
- Concurrent inference observation: 72 camera frames published, clock max gap
  `0.083 s`, joint-state max gap `0.083 s`, debug image matched source
  observation.
- Stale/missing observation rejection `0.047 s`; cancellation ROS ack `0.041 s`,
  worker cancellation ack `0.143 s`, bounded worker termination `1.58 s` and no
  late result; per-request timeout `3.02 s` with worker termination and
  late-result discard; reset during inference returned `RESET_INVALIDATED`;
  memory snapshots recorded (worker restarts reload model weights; peak total
  process RSS `3290 MiB` including simulator/monitor/motion and worker restarts).
  The final rerun ran under elevated external host load (first inference wall
  `227.9 s`), with bounded timeouts and preserved logs; all checks passed.

#### Equivalence check

`scripts/validation/perception_equivalence_check.py` compared the ROS action
result for calibration seed 1001 with the ROS-free pipeline on the identical
saved RGB observation: 7/7 detections matched, max confidence difference
`1.9e-8`, minimum mask IoU `1.0`, 7/7 color/source agreement (`artifacts/
perception/equivalence/equivalence.json`).

### RGB-D scene-understanding validation

Evidence: `artifacts/scene_understanding/` (frozen calibration/final manifests,
offline recorded-observation scenes, saved graphs/point clouds, live ROS cases
and preserved attempts, synthetic live tracking evidence, motion study, demos).
Calibration used three compatible genuine calibration observations (ROS seed
1001 and ROS-free seeds 1007/1008); older calibration artifacts with mismatched
perception configuration hashes were excluded rather than overwritten. Final
evaluation used frozen `config/scene.yaml` (config hash
`7780cf29ceabbe7f8984df7f2a95cb1da8fbd59b582dada350747d1b1f642bc6`, perception
config hash `b2f4d214c3e7d24baf3611d6624eda54e50ee951ba3feaaee9578aff75061e8c`,
frozen hash `4518d6aabd2cdd882b0bce3fec9be747c00afec727bddd1d751167da164e1f66`),
recorded observations provenance-verified against settled simulator state, and
development seeds only (held-out 9001–9100 untouched).

**Scene-focused tests:** `tests/test_scene_geometry.py` (9), `tests/test_scene_pipeline_tracking.py` (9), `tests/test_scene_graph_collision.py` (5), `tests/test_eval_scene_metrics.py` (2), `tests/ros_scene` mock integration `tests/test_ros_scene_integration.py` (7), and `tests/architecture/test_scene_boundaries.py` (5) cover calibrated back-projection/filters/table/geometry/partial/yaw, pipeline semantic consistency/unknown obstacles/tracking/spatial relations, graph validation/serialization/collision decomposition/payload integration, independent evaluator metrics/GT relations, ROS action/graph/markers/service/freshness/reset/failures/cancellation/unknown-obstacle behavior, and static privileged-boundary isolation.

**Calibration offline evaluation** (`evaluate-offline --split calibration --force`, 3 compatible genuine calibration observations: ROS seed 1001 and ROS-free seeds 1007/1008; older incompatible artifacts excluded/not overwritten): **3/3 scenes success**, 8/8 visible GT matched; XY error mean 3.21 mm / median **4.00 mm** (≤10 mm target) / p95 5.08 mm / max 5.12 mm; height error median 0.017 mm; long/short dimension error median 4.03/6.19 mm; footprint IoU mean 0.805; support accuracy 100%; 5 yaw-observable (median 1.0e-6 rad); spatial conditional accuracy 95.6% (43/45), 0 contradictions; downstream pipeline mean 0.81 s. Frozen config/manifest hashes remained unchanged.

**Final 40-scene offline evaluation** (`evaluate-offline --split final --force --save-cloud-seeds 1014,1030,1033`; provenance-verified recorded observations labeled `offline_artifact_replay`; independent evaluator GT; prior attempts preserved under `attempts/`): **40/40 scenes success**.

| Final metric (development seeds 1011–1060 subset; 238 visible physical GT) | Result |
| --- | --- |
| Reconstruction/matching | 219/238 visible physical GT matched (92.0%); VISIBLE 201/212 (94.8%); PARTIALLY_OCCLUDED 18/26 (69.2%); geometry rejection rate mean 11.6% (FLAT_GEOMETRY 24, INVALID_FOOTPRINT 11, INVALID_HEIGHT 11, VISUAL_REGION_NOT_FLAT 5, ROBOT_SURFACE_DETECTION 1) |
| Localization | XY error mean 3.51 mm, median **4.04 mm** (target ≤10 mm), p95 6.48 mm, max 31.82 mm; absolute height error median 0.030 mm, max 1.97 mm; abs z error mean 0.043 mm, median 0.016 mm |
| Geometry | long/short dimension error median 4.69/6.00 mm; footprint IoU mean 0.796, median 0.795; support-surface accuracy **100%** (219/219) |
| Yaw | 87 yaw-observable instances; median 1.25e-6 rad, p95 0.204 rad, max 1.571 rad (three near-square rectangular-block 90° axis/symmetry outliers) |
| Per-category coverage (matched/visible) | container 40/40, tray 16/16, cup 8/8, obstacle 10/10, cylinder 43/44, rectangular block 17/18, apple 15/16, orange 12/16, cube 49/54, elongated fruit 7/8, irregular composite 2/8 |
| Unknown obstacles | 20 unknown nodes, **0 false unknown nodes**; 19/19 unmatched visible GT physical instances covered by conservative unknown obstacles (100%; XY median 2.99 mm, mean 4.07 mm); 10/10 obstacle-category GT semantically matched and collision-covered (100%) |
| Spatial relations (D9 independent GT) | conditional accuracy **97.23%** (3726/3832), precision 96.53% (3726/3860), **0 contradictory predicted relations**; left_of/right_of inclusive accuracy 100.0% (conditional recall 100%), in_front_of/behind 99.65%, near 93.08%, larger/smaller 93.40%, obstructing 91.67% (precision 100%); inside/on_top_of/supported_by had zero eligible matched-pair samples in this final cohort (unit-tested separately; near threshold accuracy 52.9% reported honestly) |
| Offline timings | downstream total mean 0.887 s (median 0.744, p95 1.553, max 4.872); table plane mean 0.118 s; instance extraction/geometry mean 0.371 s; obstacle discovery mean 0.095 s; relation reasoning mean 0.025 s; semantic consistency mean 0.041 s; tracking mean 0.0014 s; collision conversion mean 0.0007 s; evaluation wall mean 13.84 s (provenance settling/rendering); process RSS mean 755 MiB (max 782 MiB) |

**Worst-case >20 mm XY investigation** (`artifacts/scene_understanding/investigation/worst_cases.json`):

- Seed 1014 `elongated_fruit_0` (31.82 mm): lying capsule ground truth (radius 22 mm, half-length 40 mm, center `[0.368, 0.328, 0.282]`) was detected/labeled as cylinder; point cloud (269 points) from visible curved surface produced an upright cylinder fit (diameter 54 mm, height 43.8 mm, center `[0.389, 0.304, 0.282]`), quality 0.879, not flagged partial; model/symmetry mismatch shifted center 31.8 mm.
- Seed 1033 `cube_0` (27.49 mm): merged duplicate detections of the same cube; mask boundary bleed (32 extra tabletop pixels) plus oblique-face outlier filtering left retained 280-point cloud in a narrow diagonal strip; top-band minimum-area rectangle produced 54.8×14.3 mm footprint instead of 56.6×56.6 mm cube, shifting center to `[0.666, 0.281]` vs GT `[0.649, 0.303]`; adjacent depth cluster appeared as unknown obstacle; quality 0.860, partial flag false.
- Seed 1030 `cube_1` (20.45 mm): partially occluded cube (`mask_occluded_boundary` fraction 0.143, partial flag true, quality 0.619, 138 points), merged duplicate detections, footprint 47.1×20.0 mm vs 45.8×45.8 mm cube, center shift 20.45 mm. These were analyzed after freeze without tuning final thresholds; all other matched instances had XY error ≤15.97 mm.

**Live ROS perception → scene → motion validation** (`scripts/validation/scene_live_validation.py`, 20 fresh development scenes, real local models, `scene.launch.py`, `eval_mode=false`, bounded batches; 27 attempt files including 6 earlier failed attempts preserved): **20/20 final SUCCESS**. All 20 `scene_freshness=STABLE_AGED`, planning-usable, `/scene/get_graph` planning-usable, runtime ROS graph free of `/sim_eval`/`/eval/`. Scene update wall mean **94.24 s** (median 84.73, p95 161.02, min 57.33, max 195.30); downstream pipeline mean **5.32 s** (median 3.72, p95 10.89, max 11.59: table plane 0.81 s, instance/geometry 2.50 s, obstacle discovery 0.34 s, relations 0.18 s, semantic consistency 0.22 s, tracking 0.003 s). Planning `rrt_connect` + TOPPRA mean 5.12 s (median 3.99, p95 9.20, max 10.41), first goal delta succeeded 20/20, min sampled clearance 23.1 mm; execution mean 0.788 s (median 0.785, max 0.841), result code 0 20/20, safety `NOMINAL` 20/20, **zero unintended contacts 20/20**, stale expected-version `SCENE_CHANGED` 20/20, post-update obsolete-plan `SCENE_CHANGED` 20/20. Process-tree peak RSS **4103.95 MiB**; available memory minimum 4723.85 MiB; host 1-min load up to 14.60; GPU temp 54.0–65.5 °C with 0 MiB GPU memory; CPU thermal telemetry unavailable. Independent monitor wall-stale e-stops under CPU contention caused 11 explicit reset recoveries across 9/20 cases (4 reset + 7 pre-motion), preserved in `safety_event_log`; every executed motion ran `NOMINAL` with zero unintended contacts. Earlier failures preserved: initial 1012/1016/1019 (`JOINT_STATE_UNAVAILABLE`/`MISSING_OBSERVATION` from joint-history clearing bug, fixed with regression test), 1015 attempt 1 (monitor latch persisted across reset; harness recovery added), 1023/1054 attempt 1 (transient post-reset `MISSING_OBSERVATION` race; retry succeeded). Client-observed max gaps during long inference reached 22.9 s camera / 4.6 s clock/joint (execution gaps ≤0.42 s) under host contention.

**Tracking validation:** synthetic deterministic fixtures passed 10/10 scenarios (ID stability stationary/moving 1.0, 0 duplicates/ID switches, occlusion/reappearance, duplicate merge, reset new ID, lifecycle expiration, out-of-order rejection, damped surface shift, explicit visually-identical exchange non-claim). Genuine live three-update sequence (`--tracking-sequence`, seed 1011, real models, `eval_mode=false`): 3/3 updates success, persistent IDs 3/3 stable (stability 1.0), 0 duplicate tracks created, 1 raw duplicate merged in update 0, drift ≤0.026 mm, TENTATIVE→CONFIRMED lifecycle, in-flight e-stop concurrency check 13.4 ms with explicit reset to `NOMINAL` during active update, no privileged interfaces (`artifacts/scene_understanding/tracking/genuine_sequence.json`).

**Offline perception-derived planning study:** seed 1011 semantic + decomposed container collision payload (7 objects): direct `INVALID_PATH` at 12.29 mm (`right_finger-scene_obj_0002`) vs RRT-Connect success (3 waypoints, 21.73 mm, 1.484 s); seed 1018 unknown-obstacle-only payload (3 OBBs): direct `INVALID_PATH` at 14.90 mm (`left_finger-scene_obj_0009`) vs RRT-Connect success (3 waypoints, 21.70 mm, 0.950 s); stale/unusable/reset-invalidated/version-mismatch rejections verified; planning-scene version 1→2; offline replay rejected by default (`OFFLINE_REPLAY_NOT_AUTHORITATIVE`).

**Public scenes and media:** `scripts/generate_scene_demos.py` generated five figures from genuine saved evidence (`docs/media/scene_rgb_instance_pointclouds.png` 314,909 bytes, `scene_3d_bounding_boxes.png` 149,351 bytes, `scene_spatial_relations.png` 63,527 bytes, `scene_unknown_obstacles.png` 146,690 bytes, `scene_perception_motion.png` 90,630 bytes; all <2 MB) with JSON evidence under `artifacts/scene_understanding/demos/`.

### Manipulation-skill validation

Evidence: `artifacts/manipulation_skills/` (frozen manifests, controlled
physical-fixture cases/attempts, live perception-driven pilot cases/attempts/
logs, harness demo outputs). Held-out seeds 9001–9100 remain untouched.

**Validation scope and current limitation:** the controlled physical fixture is
a disclosed non-autonomous fixture and is not counted as live autonomous
validation. The fresh perception-driven live ROS evidence is a five-case pilot
only. The full live family counts (>=30 container pick/place episodes
covering cubes and cylinders, >=10 relative placement, >=10 two-block stacks,
>=10 three-block stacks, >=10 marked-region pushes, and genuine physical slip
detection) have not yet been executed, and independent per-family physical
evaluation of live episodes is pending. Runtime reliability under CPU-only
host scheduling contention is audited through bounded qualification tooling;
the independent safety monitor treats scheduling gaps as diagnostics only
(never discounting wall-age timers or refreshing stale state), ignores
duplicate/out-of-order messages and older safety/diagnostics stamps, clears
latches only after a strictly newer explicit reset counter observed in a valid
generation while `NOMINAL`, and rejects stale guarded e-stop requests whose
reset-count baseline changed. See preserved per-CPU canary and stream-gap
diagnostics under `artifacts/manipulation_skills/reliability_audit/`. The
frozen full-family live manifest (80 development-seed episodes: 30 container
pick/place covering cubes and cylinders selected for existing release-clearance
compatibility, 10 relative `left_of`, 10 two-block stacks, 10 three-block
stacks, 10 marked-region pushes, and 10 genuine low-effort slip experiments)
and its resumable fresh-stack runner plus independent evaluator-only physical
checks are implemented and software-fingerprinted; the full cohort has not
been executed. Bounded runtime qualification uses a separate-process stream/
TF/camera monitor, resource/thermal preflight, focused live cancellation,
deliberate e-stop with explicit reset, and genuine stale-state monitor fault
tests, plus a bounded live pick/place episode with evaluator-only physical
evaluation. The frozen manifest hash is
`a306bdac0d08fdebb79133daf2a5497a68ae17c20101850bbd4076836e901c80`
(prior candidate `c2fff05b…` and `5d53cfe5…` archived in manifest history);
all config/runtime/script fingerprint checks pass and the full 80-episode
cohort remains unexecuted.

**Bounded runtime qualification (CPU-only, real pinned models, one fresh
privileged stack, development seed 1009, evaluator-only ground truth):** the
nominal episode completed in 516.31 s with `pick` `SUCCESS` (38.17 s) and
`place` `SUCCESS` (128.36 s); initial scene update 210.11 s (`STABLE_AGED`,
197.31 s inference), targeted post-observation 106.63 s (53.76 s inference),
and all independent physical checks passed (lift 0.1622 m, transport 0.1958 m,
target bottom 0.26799 m on floor 0.26800 m, container XY offset 2.84/0.48 mm,
neighbor displacement 3.2e-6 m, settle drift ~5e-13 m, nominal final safety,
zero contact faults). One startup-period host-pause monitor stale latch was
recovered by explicit `safety/reset` in 0.377 s before manipulation; runtime
boundary checks passed before/after. Focused fault qualification passed:
cancellation ack/result 0.0215/0.0439 s, post-stop movement 0.0037 rad;
deliberate e-stop trigger 0.0127 s / abort result 0.0349 s / hold drift
8.6e-5 rad / explicit-reset service 0.0131 s / recovery 0.0216 s; genuine
stale-stream detection/latch 2.58 s with explicit-reset recovery 0.0202 s.
Nominal stream metrics: joint/clock/TF p95 gaps 18.0/18.2/20.5 ms, max gaps
6.17/6.16/6.18 s under residual host scheduling pauses, joint simulation-stamp
age p95 10 ms, 27 monitor scheduling-gap warnings (max 2.93 s; diagnostics
only), required TF frames present, rendering 106 frames at 0.227 Hz with zero
failures; peak tree RSS 5335.64 MiB, minimum available RAM 3415.09 MiB, mean
2.97/max 5.54 CPU cores, 138 threads max, peak load 9.74; CPU thermal telemetry
unavailable in WSL2. Evidence:
`artifacts/manipulation_skills/reliability_audit/qualification/`.

**Controlled physical-fixture validation (disclosed non-autonomous fixture;
exact fixture geometry, in-process MuJoCo contact physics; frozen manifest
`dea242e51656fbde23a93a4ff9468b0e6225577d6407869d29c790b838449812`):**
80/80 episodes completed; **76/80 success (95.0%)**, all family thresholds met.
All 80 episodes ended with `NOMINAL` safety and zero safety faults; final
holding states were recorded for all episodes (59 `RELEASED`, 9 `LOST` on
genuine low-effort slip, 12 `EMPTY`). Evidence preserves 80 final attempt files
plus earlier probe/pre-fix runs (`controlled_pre_fix`,
`controlled_run2_before_push_fix`, `controlled_probe_pre_final`,
`controlled_pre_relation_fix`, `controlled_relation_fix_intermediate`).

| Family (controlled fixture) | Episodes | Successes | Rate | Threshold | Failed seeds / outcomes | Mean episode wall |
| --- | --- | --- | --- | --- | --- | --- |
| Pick/place into container | 30 | 29 | 96.7% | 80% | 1003 `NO_GRASP_FEASIBLE` (short cube blocked by close neighbor; top-down only feasible class) | 11.23 s |
| Relative placement (`left_of`) | 10 | 10 | 100% | 80% | none | 10.19 s |
| Two-block stack | 10 | 10 | 100% | 80% | none | 10.14 s |
| Three-block stack | 10 | 10 | 100% | 80% | none | 19.79 s |
| Marked-region push | 10 | 8 | 80.0% | 80% | 1043 `PUSH_UNSATISFIED` (0.3099 m longitudinal, 0.0444 m lateral vs 0.030 m tolerance; final region containment physical objective still held), 1050 `MOTION_PLAN_FAILED` (joint discontinuity 0.2784 rad > 0.2200 at push waypoint 1) | 5.14 s |
| Low-effort slip stress (`close_max_effort_n=0.2`) | 10 | 9 | 90.0% | 90% | 1003 `NO_GRASP_FEASIBLE` (blocked-neighbor seed cannot form a grasp candidate before effort physics; genuine non-lift) | 6.38 s |

Controlled fixture details: 80 cases were saved with per-episode independent
ground-truth physical evaluation (placement containment/on-floor, relative
left-of, stack height chains, push region containment/displacement, slip
non-lift), safety state, final holding state, and contact summaries; zero
contact-fault entries were recorded in the final episode states; overall wall
mean 10.66 s, median 10.26 s, max 21.91 s.
The fixes verified during development (preserved in attempts/probe/pre-fix
runs): container post-release retreat clearance margin (release gap raised
from 0.032 to 0.052 m so the conservative Panda hand collision mesh clears the
container rim while the workspace holds), relative placement gap 0.030 m and
bounded free-axis offsets so boundary-constrained left-of placements remain
inside the table margin, grasp-approach Cartesian RRT fallback for IK branch
discontinuities, push orientation selection between tool-minimal yaw and its
180° flip by IK joint-limit margin plus finer Cartesian retry and a 0.45 m
push displacement bound, fixture arm-goal waiting aligned with the
controller's 2.0 s goal-time-tolerance window, MuJoCo `noslip_iterations="2"`
to remove artificial soft-contact slip creep for stable grasps while
preserving genuine low-effort slip, support-adjacent post-release retreat
allowing only narrow gripper links near the released object and supporting
block, push retreat 0.15 m so the pushed object clears conservative
robot-exclusion volumes for fresh observation, support-plane-aware elevated
geometry plus midpoint-grid footprint overlap for geometric on-top support
relations so stacked objects remain verifiable when their support is carried
over explicitly from the prior freshness-validated observation (the stacked
target itself is always freshly observed). These are engineering fixes to
model/physics constraints; no safety thresholds were relaxed.

**Harness smoke:** `scripts/demo_skills.py --mode controlled` verified
`pick_place_container` (pick + place outcomes `SUCCESS`) and `motion_skills`
(`move_to_perception_pose`, `move_home`, `retreat` all `SUCCESS`) with saved
JSON under `artifacts/manipulation_skills/demos/`.

**Fresh perception-driven live ROS pilot (real local pinned Grounding DINO
Tiny + SAM 2.1 Hiera Tiny models, `skills.launch.py`, `eval_mode=false`,
runtime privileged-interface audit; frozen manifest
`06fbeeca9bd77af8f9280641e45e106b6f8ce2ba4092ed2f6169b013cfc26358`, 11 config
hashes, 92 runtime/interface/launch source hashes, CPU-only profile, 640×480
camera at 0.25 Hz, development seeds 1011/1033/1049/1050/1052):** **5/5 cases
succeeded** under the single frozen manifest. Each case launched a fresh stack,
selected its target/destination only from the live `/scene/get_graph`
observation using color/shape/label query phrases, and executed catalog skills
through `/skills/execute`:

| Live case | Scenario | Seed | Skills / outcomes | Case wall | Recoveries during case | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| `cube_pick_place_container` | `basic_pick_place` | 1011 | `pick` SUCCESS, `place` SUCCESS | 363.88 s | 1 (`joint_state_stale` post-inventory; reset 0.45 s) | red cube into observed blue container |
| `cylinder_pick_place_region` | `basic_pick_place` | 1033 | `pick` SUCCESS, `place` SUCCESS | 293.37 s | 2 (latch across scenario reset; `joint_state_stale` post-inventory; resets 0.41/0.42 s) | blue cylinder into observed marked region |
| `relative_placement_left_of` | `spatial_placement` | 1049 | `pick` SUCCESS, `place` SUCCESS | 276.85 s | 0 | red cube `left_of` observed green cylinder |
| `two_block_stack` | `stacking` | 1050 | `pick` SUCCESS, `stack` SUCCESS | 249.74 s | 1 (`clock_stall` post-inventory; reset 0.42 s) | yellow cube stacked on observed red cube |
| `push_region` | `pushing` | 1052 | `push` SUCCESS | 243.39 s | 0 | yellow cube pushed into observed marked region |

All 9 executed skills returned `SUCCESS`, all final safety states were
`NOMINAL` with zero contact faults, and every runtime boundary audit found no
`/sim_eval` service or topic before or after its case. Case wall times were
243.39–363.88 s (mean 285.44 s, median 276.85 s); process-tree peak RSS was
4592.69 MiB (models + simulator + scene + motion + safety + skill server +
driver). The four reset recoveries above were triggered by independent-monitor
wall-stale/clock-stall conditions under CPU-only host scheduling; all reset
attempts succeeded (0.41–0.45 s) and are preserved in each case's
`recoveries_during_case`. The frozen-manifest attempts are all preserved:
12 JSON files under `live_pilot/attempts/` with this manifest (the 5 successes
plus 7 failed `ESTOPPED` attempts under CPU contention — 6 cylinder and 1
relative — retried with fresh stacks), and 80 attempt JSONs total across all
development manifests plus 17 superseded case/manifest snapshot directories
under `live_pilot/`. Logs are preserved under `live_pilot/logs/`. No safety
threshold was disabled or relaxed.

Stack verification evidence for seed 1050: the stacked target was freshly
observed (`target_partial_observation=false`, `xy_error=1.58 mm`), while the
support cube was explicitly reused from the prior freshness-validated scene
because the stacked cube occluded it (`support_fresh=false`, basis
`carried_over_prior_observation`); reconstructed support-plane elevation gave a
5.31 mm vertical gap, 1.0 footprint overlap and 1.67 mm center offset, and both
`on_top_of` and `supported_by` relations were `ASSERTED`. Covering scene fixes:
`_node_to_spatial` reconstructs the support plane from the node bottom minus
its recorded bottom offset (works over ROS scene-graph transport without node
metadata), and `relations.py` uses midpoint-sampled footprint overlap plus
geometric top-contact support attribution so near-equal footprints are not
rejected by boundary-only sampling. Final successful cases and preserved
attempts all used the frozen manifest above (`manifest_hash` matches on every
case JSON).

### Local symbolic-planning validation

`embodied_task_planning` was validated with a separate 8-case calibration split
for prompt/schema and repair-policy tuning before freezing the final manifest.
The frozen manifest (`planning_manifest.json`, content hash
`cabcfefe5a89f52b082d2a7e6ab842b81850516da5f17ba67d015afedca9fb39`,
config/catalog/scene hashes verified) contains 46 instruction-scene pairs across
20 instruction families: 26 explicit synthetic fixtures and 20 recorded-
observation scene graphs; 28 expect executable `PLAN` outcomes and 18 expect
deterministic `INFEASIBLE` (8), `NEEDS_CLARIFICATION` (6), or
`PERCEPTION_NEEDED` (4) outcomes. Deterministic grounding/guard checks match
all 46 expected statuses before model generation; the 28 `PLAN` cases are the
only cases that invoke the local model. Independent evaluator
`embodied_eval.planning_metrics` re-simulates plan effects against expected
goals/constraints/targets/protected objects and checks safety/non-catalog/
unknown-ID/raw-pose content; it never imports the planner.

| Model | Outcomes correct | Feasible plans | First-attempt semantic valid | Post-repair semantic valid | Wall mean / median / p95 / max (s) | Peak Ollama RSS (MiB) |
| --- | --- | --- | --- | --- | --- | --- |
| `qwen2.5:1.5b-instruct` | 43/46 (93.5%) | 25/28 (89.3%) | 28.6% | 89.3% | 31.3 / 29.5 / 86.7 / 141.8 | 2537 |
| `qwen3:1.7b` | 46/46 (100.0%) | 28/28 (100.0%) | 64.3% | 100.0% | 37.5 / 36.2 / 125.4 / 128.1 | 6138 |

Independent invalid-plan acceptance count: selected 0, comparison 0; security guard cases (0 non-catalog, 0 unsafe content for selected).

The calibration split (8 cases: 6 model-planned feasible cases plus 1
clarification and 1 infeasible guard; 8 families) was used for tuning before
final freezing. Both selected and comparison models passed 8/8 calibration
outcomes after bounded repair; calibration evidence/latencies are preserved
under `artifacts/task_planning/runs/<model>/calibration/`. A larger `qwen3:4b`
calibration was attempted and abandoned as unsuitable: its completed cases took
168.3 s (success, 0 repairs) and 448.2 s (failed after 2 repairs) with peak
Ollama RSS ~3174 MiB and min available RAM ~3730 MiB on the 9.7 GiB CPU-only
host, exceeding practical latency/resource budgets; its partial calibration
evidence is preserved under `artifacts/task_planning/runs/qwen3_4b/` and it was
not evaluated on the final frozen set.

Final frozen-set per-model details (same manifest, two compact local CPU models):

- **qwen2.5:1.5b-instruct:** **43/46 outcomes correct (93.5%)**; feasible executable plans 25/28 (89.3%); first-attempt semantic valid 28.6% of 28 model-planned cases; semantic valid after <=2 repairs 89.3%; repair frequency 71.4%; successful repair rate 85.0%; invalid plans accepted 0; non-catalog/unsafe cases 0/0; clarification 6/6; impossible rejection 8/8; perception-needed 4/4.
  Wall latency across all cases mean 31.3 s, median 29.5 s, p95 86.7 s, max 141.8 s; peak Ollama RSS 2537 MiB; min system available 5148 MiB; peak load1 7.88; model-load max 3.6 s; token totals prompt 98319, output 14483.

- **qwen3:1.7b:** **46/46 outcomes correct (100.0%)**; feasible executable plans 28/28 (100.0%); first-attempt semantic valid 64.3% of 28 model-planned cases; semantic valid after <=2 repairs 100.0%; repair frequency 35.7%; successful repair rate 100.0%; invalid plans accepted 0; non-catalog/unsafe cases 0/0; clarification 6/6; impossible rejection 8/8; perception-needed 4/4.
  Wall latency across all cases mean 37.5 s, median 36.2 s, p95 125.4 s, max 128.1 s; peak Ollama RSS 6138 MiB; min system available 2038 MiB; peak load1 8.15; model-load max 28.7 s; token totals prompt 79842, output 11521.

Per-family selected-model outcome-correct rates: adversarial input 1/1, ambiguous reference 3/3, arrange order 2/2, constraint protection 2/2, contradictory constraints 2/2, holding precondition 1/1, impossible geometry 3/3, missing object 2/2, multi object move 1/3, obstruction removal 1/1, pick place container 4/5, place region 2/2, preserve relation 1/1, push region 3/3, quantifier selection 3/3, relative placement 3/3, stack order 2/2, uncertain observation 2/2, underspecified destination 3/3, unsupported or unsafe 2/2.

Real-model ROS validation (`task_planner_node`, `qwen2.5:1.5b-instruct`, digest verified, isolated ROS domain 93): **PASS** — `busy_and_scene_change_late_response`=pass, `missing_model`=pass, `model_preflight`=pass, `real_model_cancellation`=pass, `real_model_timeout_late_response`=pass, `real_schema_constrained_plan`=pass, `runtime_interface_boundary_audit`=pass, `stale_scene_precheck`=pass, `unavailable_server`=pass, `unsafe_instruction_boundary`=pass; real plan wall 94.7 s, timeout wall 1.6 s, cancel ack/result 0.07/0.10 s. Checks cover schema-constrained real generation/feedback/result fields, busy rejection, real `SCENE_CHANGED` late-result rejection, pre-generation stale version/freshness `STALE_SCENE`, request timeout and real cancellation with late-response discarding and immediate node responsiveness, deterministic unsafe/ambiguity guards, `OLLAMA_UNAVAILABLE`, `MODEL_UNAVAILABLE`, and runtime graph absence of execution/privileged interfaces.

Preserved attempts/failures: an initial frozen-run attempt after manifest freeze was stopped after exposing a constraint-field ordering ambiguity for recorded `scene_obj_*` IDs in the compact prompt; its three completed case records/log are preserved under `artifacts/task_planning/runs/qwen2.5_1.5b-instruct/final_attempt1/` and superseded case files are archived in the final `attempts/` directory. Generic constraint/goal field semantics were clarified in the prompt/repair feedback, and the full final run was rerun (all raw outputs/attempts preserved). Final failed cases remain recorded: selected F01_pick_place_container_seed_1011, F09_multi_red_designated_seed_1013, F10_multi_red_designated_seed_1018 and comparison none (see summaries/per-case records). `qwen3:4b` calibration evidence is preserved under `artifacts/task_planning/runs/qwen3_4b/calibration/`.

### Behavior-tree executive and bounded live qualification

`embodied_executive` provides a ROS-independent `py_trees` behavior-tree core
and a thin non-blocking ROS 2 adapter layer. It coordinates the existing local
symbolic planner, scene, skill, motion and safety interfaces; it never writes
actuators, generates trajectories, accesses privileged simulator state or
evaluator modules, disables safety/validation, or fabricates success. The
executive requests one independently validated `PLAN` directly (using the
planner's authoritative deterministic clarification/perception/infeasibility
guards without an `EXTRACT_QUERIES` pre-pass; standalone extraction mode remains
available on `/planner/plan_task`). CPU-only execution defaults to
`held_grasp_visual_verification: false`, injecting `visual_verification=false`
for pick and relying on proprioceptive hold evidence with mandatory fresh
post-placement and final goal verification. Recovery uses configured bounded
failure-to-action chains, persistent global budgets, targeted/inventory
re-perception, ranked alternative grasps, symbolic `REPAIR` re-planning with
independent revalidation, and explicitly gated safe termination; fatal safety
outcomes attempt no recovery and e-stops are never auto-cleared.

**Bounded genuine qualification runner:** `scripts/validation/executive_qualification.py`
runs one isolated stack per case with resumable per-case records, preserved
attempts, evaluator-side injection metadata, resource/load sampling and a
separate deterministic-plan injection server for fault scenarios. The final
development-seed run produced **13/13 current PASS** cases (2 nominal real-model
cases + all 11 evaluation-only fault scenarios; 0 failed, 0 not run), with 43
attempt snapshots preserved (including 30 superseded/failed earlier attempts
such as host-pause latches and fixed harness defects). Nominal cases used the
selected local `qwen2.5:1.5b-instruct` model (digest
`65ec06548149b04c096a120e4a6da9d4017ea809c91734ea5631e89f96ddc57b`),
`eval_mode=false`, real MuJoCo/RGB-D perception and `eval_mode`-restricted
evaluation tooling. Committed config hashes, including
`config/executive.yaml` (`9b096ee879cc612eaf5dbbb88d4ba269c27f0f97d88fa2ebddad1a50ccb87e9e`),
and harness overrides were recorded in every case JSON under gitignored
`artifacts/executive/qualification/cases/`.

| Qualification case | Scenario / seed / attempt | Evaluation-only injection and verified behavior | Final status / wall |
| --- | --- | --- | --- |
| `nominal_pick_place_container` | `basic_pick_place`, 1012, attempt 22 | Real local model; pick + place both `SUCCESS`, 2/2 steps, zero recoveries; final fresh observation scene v2 `STABLE_AGED` independently verified `inside(scene_obj_0004→scene_obj_0003)` | `SUCCESS`, 363.4 s |
| `nominal_relative_placement` | `spatial_placement`, 1049, attempt 3 | Real local model; final fresh observation scene v2 verified `left_of(scene_obj_0004→scene_obj_0001)`; execution 0 ended `ESTOPPED` on a pre-completion host-pause monitor latch with zero skill dispatches, recovered only by the disclosed bounded operator reset; execution 1 completed pick + place `SUCCESS` | `SUCCESS`, 418.5 s |
| `grasp_failure` | `basic_pick_place`, 1011, attempt 2 | Plan-response physical displacement of observed red cube; pick `GRASP_NO_CONTACT` (11.8 s skill wall), three bounded `REFRESH_SCENE_TARGETED` recoveries, safe terminal failure; no skill success claimed | `FAILED/BUDGET_EXHAUSTED`, 177.3 s |
| `grasp_slip` | `basic_pick_place`, 1011, attempt 1 | Eval-only open-gripper during lift; measured width changed `0.0456 m` (limit `0.0080 m`), outcome `GRASP_SLIP`; four targeted refreshes + symbolic replan, successful re-grasp on retry, then place blocked by partial container observation and safe termination | `FAILED/PRECONDITION_FAILED`, 218.5 s |
| `object_displacement` | `basic_pick_place`, 1011, attempt 1 | Plan-response physical container displacement; place detected `SCENE_CHANGED`, inventory + targeted refresh, symbolic `REPAIR` candidate independently rejected (`INVALID_PLAN`), safe termination | `FAILED/INVALID_STATE`, 233.2 s |
| `temporary_perception_failure` | `basic_pick_place`, 1011, attempt 1 | `DetectObjects` proxy failed request 1; bounded second observation succeeded; pick + place both `SUCCESS` with final fresh `VERIFIED` goal | `SUCCESS`, 164.1 s |
| `occlusion` | `basic_pick_place`, 1011, attempt 1 | Pre-observation physical placement of target behind container; three perception requests/two targeted retries observed partial/occluded target; explicit `PERCEPTION_NEEDED` with zero skill dispatch | `PERCEPTION_NEEDED/PERCEPTION_REQUIRED`, 189.5 s |
| `unreachable_grasp` | `basic_pick_place`, 1011, attempt 1 | Pre-observation physical displacement to `[0.77, 0.40]`; deterministic validation rejected as `OBJECT_UNREACHABLE` before tree build/skill dispatch | `INFEASIBLE/OBJECT_UNREACHABLE`, 159.8 s |
| `obstructed_motion` | `basic_pick_place`, 1011, attempt 3 | Schema-valid synthetic planning obstacle injected in `GetSceneGraph` calls 2–3; pick `NO_GRASP_FEASIBLE`, recovery chain `REFRESH_SCENE_TARGETED` → `ALTERNATIVE_GRASP` → `SYMBOLIC_REPLAN`, bounded terminal failure | `FAILED/NO_GRASP_FEASIBLE`, 175.9 s |
| `unexpected_collision` | `basic_pick_place`, 1011, attempt 2 | Eval-only physical displacement of spare cylinder into actual world-space `panda_link5`; genuine `robot_object_contact` -> safety `DEGRADED`; executive stopped immediately with `SAFETY_NOT_NOMINAL`, `estop_auto_cleared=false`, no safe-termination motion | `FAILED/SAFETY_NOT_NOMINAL`, 150.3 s |
| `stale_scene` | `basic_pick_place`, 1011, attempt 1 | `GetSceneGraph` call 2 returned explicit `STALE`/not planning-usable graph; pick rejected `SCENE_NOT_USABLE` before motion; `REFRESH_SCENE_INVENTORY` succeeded and retried pick completed; place was later stopped safely by an independent host-pause monitor fault with held state verified | `FAILED/SAFETY_NOT_NOMINAL`, 236.4 s |
| `invalid_llm_plan` | `basic_pick_place`, 1011, attempt 1 | `PlanTask` proxy corrupted first `PLAN` response with `ghost_object_999` while preserving outer success; executive trace `plan_rejected`/`INVALID_PLAN` before any skill execution; second plan validated and completed pick + place `SUCCESS` | `SUCCESS`, 162.8 s |
| `user_cancellation` | `basic_pick_place`, 1011, attempt 4 | Client cancellation during active first pick; cancellation ack `0.0432 s`, cancel request-to-result `5.7041 s`, 2 late results discarded, max joint velocity after cancel `0.0 rad/s`, `CANCELLED` | `CANCELLED/CANCELLED`, 106.1 s |

**Harness overrides (recorded in every case JSON; committed defaults otherwise):**
camera `0.25 Hz` 640×480, RTF `1.0`, perception/scene timeouts `420 s`,
observation wait `60 s`, action-result margin `10 s`, planner timeout `300 s`
with `10 m` keep-alive, executive tick `0.02 s` with tracing enabled, auxiliary
nodes `nice 10` while `sim_node`/`safety_monitor_node` retain default priority
on the reserved safety CPU, and the local Ollama server's worker threads pinned
to CPUs 1–7 so selected model/digest remain the committed defaults. Nominal-only
bounded operator `/safety/reset` recovery is permitted after a host-pause
monitor latch that occurs before any step completes when skill state is not
busy and holding state is confirmed `EMPTY`/`RELEASED`/`LOST` and velocity is
bounded; every failed execution trace is preserved and the executive never
clears an e-stop itself. The relative-placement case used one such reset
(0.166 s) after execution 0 stopped with zero skill dispatches; its record
contains both executions.

**Resources and preserved evidence:** the 13 current cases used 4,695 sampler
samples; minimum system available memory was `3,138.99 MiB`, peak system load1
was `15.26` during real-model qualification, and CPU thermal telemetry is
unavailable in WSL2. Nominal instruction wall times were `363.4 s` and
`418.5 s` (the latter includes the preserved operator-recovery execution);
fault-case wall times were `106.1–236.4 s`. Every case record includes
committed config hashes, harness overrides, evaluator JSONL injection
metadata, trace path and logs; failed/superseded attempts (including reversed
TF lookup, dropped plan-server fault arguments, and an unsupported extra
metadata key in the obstacle-injection helper) are preserved under each case's
`attempts/` directory. These bounded single-case/development-seed qualification
results are component evidence, not a randomized benchmark population; the
frozen 80-episode manipulation-family cohort remains deferred/NOT RUN, held-out
seeds 9001–9100 remain untouched, and all larger full-system benchmark
profiles and ablations remain **NOT RUN** (Smoke 12 executed; see
BENCHMARKS.md).

### Unified full-system bringup, CLI, benchmark manifests, runner and evaluator

The unified `embodied_bringup/system.launch.py` brings up all autonomy nodes in
one launch with installed package-share configuration and safe CPU-only
defaults (`eval_mode=false`, camera 0.25 Hz, planner `qwen2.5:1.5b-instruct`,
bounded timeouts, model-unload default `planner_keep_alive=0s`, optional
proprioceptive held-grasp verification via `held_grasp_visual_verification`,
auxiliary CPU pinning away from the reserved safety CPU on ≥8-CPU hosts,
`safety_core_placement=auto`/explicit/disabled).
`system_readiness_probe` latches `/system/ready` only after all required action/
service interfaces, joint-state liveness, simulator safety `NOMINAL` and
monitor `NOMINAL`/`WARNING` are observed for a settle window; `instruction_cli.py`
independently checks readiness and waits before submitting a goal. The CLI
emits structured human or JSON results (including trace ID/path and goal/
safety fields), supports `--save-result`, bounded timeout and SIGINT cancel
handling, and maps statuses to distinct exit codes. It exposes no overrides
that disable validation, safety, collision checking or privileged isolation.

`scripts/benchmark_runner_supervised.py` tests cover outer SIGTERM→CLI SIGINT
cancellation, SIGINT→SIGTERM escalation for a stuck CLI, graceful startup
launch-group stop, partial attempt metadata/supervisor sidecars,
timestamp-based active-attempt scoping, argument forwarding and wrapper
script path/SHA-256 metadata identity (the wrapper is outside the manifest
software hash map and does not alter manifest hashes or semantics).
`embodied_eval.benchmark_manifest` and `scripts/validation/benchmark_manifests.py`
freeze and validate eight versioned manifests (consolidated physical
manipulation successor, corrected full-system Smoke v2 12/Standard 50/
Extended 100, deferred nominal 20, deferred fault 33, ablation suite 22,
bounded qualification 1, with `eval_mode=false` and public fresh scene-graph
evaluation). Standard uses seeds 9001–9050 as a nested first-50 subset of
Extended 9001–9100 (same family/instruction/scenario/configuration per shared
seed); no held-out seed has been executed or consumed. Tests cover deterministic
hashes, tamper rejection, duplicate IDs, missing fields, split/seed overlaps,
invalid family/profile relations, held-out development gating, qualification
`eval_mode=false` requirements, frozen-manifest archive-on-refreeze and live
software/config hash mismatches. `scripts/validation/benchmark_protocol_validation.py`
tests cover scenario/selector/protected-object/destination/region existence,
instruction parser support and attribute/color/relation consistency,
criteria/instruction family alignment, pre-satisfied initial goals,
expected-status/classification consistency, required evaluation-mode metadata,
fault-probe triggerability/invocation rules and documented cross-profile seed
overlaps; the preserved executed Smoke v1 manifest is verified to fail with all
documented defect classes while corrected Smoke v2 passes. `system_benchmark_runner.py`
tests cover dry-run/bounded batch (1–3, default 1), pending listing, held-out
rejection in development mode, explicit resume/retry/force, explicit
incompatible-record requalification preserving old attempts, unique
non-overwriting attempts, host preflight block detection, host-pause vs other
failure classification, committed runtime-profile launch-argument wiring,
thread environment propagation, stream arrival-gap tracking, fault-probe guard
and pre-submission infrastructure classification, first-attempt vs retry vs
final category accounting and partial-run `aggregate_status=PARTIAL`.
`embodied_eval.system_metrics` and `public_scene_metrics` tests cover
independent physical success overriding self-reported success, independent
success with failed self-report, safe refusal/clarification and fault-handling
success excluded from task success, pre-satisfied/no-state-change invalid
benchmark cases, relative `right_of` support, fault-probe invocation
requirements, infrastructure interruption categories, protected-object
constraints, explicit denominators including not-run episodes,
recovery/collision/constraint/latency/resource aggregation, `eval_mode=false`
public-scene geometry/inside-relation checks with no privileged ground truth,
and NOT_RUN behavior without fabricated values.

**Startup audit (passed):** unified launch with default `eval_mode=false`,
development seed 1013, domain 93: all nine nodes present; `/system/ready` true;
safety and monitor `NOMINAL`; zero privileged services/topics and zero
autonomous privileged clients; clean shutdown with no remaining autonomy
processes; 20.4 s from preflight start (including the 5 s scheduler canary) to
readiness and 27.2 s total audit wall. Earlier failed startup-audit logs
(missing installed scenario path, QoS mismatch on best-effort `/joint_states`,
and host-pause monitor latches) are preserved in gitignored
`artifacts/system_integration/startup_audit_run/`; fixes were package/share
installation, best-effort joint-state subscriptions, explicit ROS domain
propagation and auxiliary CPU pinning/safety-core placement, never threshold
changes.

**Bounded end-to-end live instruction qualification (passed on fresh
attempt):** qualification case development seed 1012, `basic_pick_place`,
instruction "Pick up the red cube and place it inside the blue container.",
real local `qwen2.5:1.5b-instruct` preflight/digest/warmup verified,
`eval_mode=false` (no `/sim_eval` interfaces or fault proxies), manifest hash
`03a55da6…`. The runner preflight recorded host memory/swap/load/pressure,
stray-process, Ollama placement (CPUs 1–7, nice 10) and scheduler-canary
evidence; scheduler monitoring continued during the bounded attempt. The
successful attempt (attempt 4 overall; attempt index 04) completed in 461.5 s
episode wall / 404.9 s CLI wall with no operator resets or startup latches:
readiness nominal; local planner produced a validated 2-step pick/place plan
from the live scene; both skills completed; fresh final goal verification
confirmed `inside(scene_obj_0004->scene_obj_0003)` at scene version 2; the
independent evaluator consumed the fresh post-instruction public scene graph
(no privileged ground truth; target footprint inside container interior within
10 mm tolerance, target bottom within configured floor tolerance, `inside`
relation `ASSERTED`, final safety nominal); trace (26 events) and
`/bt/snapshot` (status SUCCESS) were present; runtime boundary had zero
privileged services/topics and zero autonomous privileged clients before,
after and at final checks; process teardown left no remaining autonomy
processes (perception_node exceeded the launcher's 5 s SIGINT grace under CPU
load and required the launcher's built-in SIGTERM escalation; the harness then
stopped the launch process after its bounded stop window, returncode -15). The recorded
per-CPU scheduler monitor saw host pauses (max 3.68 s) without a safety latch
on this attempt. Earlier preserved attempts are: attempts 1–2 (startup host
pause monitor latch, readiness timeout 180 s, no instruction submitted) and
attempt 3 (instruction submitted; safe `ESTOPPED` stop from host-pause
`joint_state_stale` during initial perception, 390.1 s CLI; independent public
evaluation correctly reported target not yet inside and non-nominal final
safety). One noisy host preflight canary blocked a rerun without launching or
consuming an attempt. Evidence is preserved under gitignored
`artifacts/system_integration/qualification/` (attempt records, logs,
invocation/preflight/result JSON and attempt run directories). These are
bounded single-case component/integration qualification results, **not**
benchmark results; the Smoke 12 profile was executed in bounded batches
(host-stall-dominated; see BENCHMARKS.md) and all larger benchmark
profiles/cohorts/ablations/held-out evaluations remain **NOT RUN** and held-out
seeds 9001–9100 remain untouched.

## 6. Known test limitations

- Rendering/calibration and ROS RGB-D rendering integration tests require
  headless EGL and run locally, not in lightweight CI. The default isolated
  renderer process adds a separate child (~474 MiB RSS at 320×240) and bounded
  startup/shutdown/crash handling; a crashed or timed-out renderer stops
  publishing frames until an explicit scenario reset replaces it (no automatic
  restart loop). Offline/ROS tests verify bit-exact RGB-D equivalence, GIL
  isolation, dropped stale generation/scenario frames, reload reuse, cleanup and
  safety responsiveness. Live full-stack qualification and Smoke execution
  remain blocked by external host physical memory/CPU conditions documented in
  BENCHMARKS.md Section 19.5; no safety threshold or retry criterion was
  relaxed. Non-rendering simulation core, fixture smoke, and simulation ROS
  interfaces/actions/safety tests run in CI.
- Architecture checks combine AST static analysis with runtime ROS graph/service
  and telemetry audits; this is an architectural boundary, not a complete
  security sandbox.
- Validation scripts verify components/dependencies and bounded startup/live
  checks, not a complete autonomous benchmark population. Benchmark manifests,
  runner and independent evaluator are implemented and unit/dry-run tested, but
  no full-system benchmark profile, consolidated 80-episode cohort, deferred
  population, ablation or held-out evaluation was fully executed; the original
  Smoke 12 v1 profile was executed in bounded batches (host-stall-dominated; see
  BENCHMARKS.md Section 18) and corrected Smoke v2 final-manifest execution was
  stopped as **BLOCKED/PARTIAL** after three consecutive scheduled episodes
  failed with primary `HOST_SCHEDULING_STALL` or host-pause safety latches
  (seeds 1001/1002 readiness latches; seed 1003 initial-observation `ESTOP` on
  `clock_stall`/`joint_state_stale 2.515 s`, supervised CLI cancellation,
  clean shutdown; 3 infrastructure interruptions, 9 not_run = seeds 1004–1012
  remaining; Section 19). Process-isolated rendering was then implemented and
  verified offline/ROS (host-resource preflight blocked a full-stack retry:
  Windows host free physical RAM 1186.5–1309.8 MiB, physical load 91–92%,
  commit headroom 4273 MiB, guest MemAvailable 7644 MiB, preflight canary
  43.7 ms; no benchmark attempts consumed; Section 19.5), while all larger
  benchmark suites remain NOT RUN.
  Bounded end-to-end unified-system qualification passed once on development
  seed 1012 with `eval_mode=false` and independent public-scene evaluation;
  earlier host-stall attempts are preserved and no safety threshold was
  changed. Corrected Smoke v2 adds static protocol/scenario validation,
  explicit evaluation-mode metadata, pre-satisfied/no-state-change invalid-case
  handling, fault-probe invocation enforcement, relative `right_of` and other
  relation support, independent outcome categories (task success,
  clarification/rejection, fault-handling success, infrastructure
  interruption, invalid case, task failure), separate first-attempt/retry
  category accounting, committed runtime-profile/thread-environment wiring,
  CPU-only Ollama warmup and post-load placement, process-tree affinity/nice/
  thread audit, per-CPU utilization and ROS stream arrival-gap evidence, plus
  the signal-safe `benchmark_runner_supervised.py` outer-signal cancellation/
  escalation/partial-metadata wrapper. External host scheduling stalls remain
  dominant: the pre-final archived attempt hit monitor `ESTOP` with scheduler
  max gap 4.2737 s; final-manifest seeds 1001/1002 hit readiness latches with
  scheduler max gaps 2.0009 s/0.8203 s; seed 1003 hit host-pause `ESTOP`
  (scheduler max 3.1063 s, stream max gaps 3.068–3.084 s, peak load1 9.837,
  peak RSS 4197.48 MiB, min available 3283.47 MiB); no safety thresholds,
  success definitions, prompts, models or seeds were tuned.
- Motion collision checking is discretized at ~0.02 rad path resolution (and
  ~0.015 rad OMPL internal validity) and is resolution-dependent rather than a
  continuous collision proof; configured clearances are not a universal bound
  on tracking error or future perception uncertainty. Carried-object transport
  is a controlled grasp fixture with disclosed estimated geometry.
- Safety validation uses synthetic ROS joint-state injection for monitor
  escalation; it does not modify live simulation state. Simulation safety
  behavior is not hardware-certified. CPU thermal telemetry is unavailable on
  the WSL2 host; bounded batches/cooldowns were used and GPU telemetry was not
  used as a CPU proxy.
- Manipulation-skill validation combines a disclosed controlled physical
  fixture (exact fixture geometry and in-process execution; explicitly not
  autonomous perception) with a fresh live perception-driven ROS pilot. Grasp
  and placement synthesis is single-view and conservative; short cubes blocked
  by nearby objects can still yield `NO_GRASP_FEASIBLE`, and pushing relies on
  simulated friction and can drift laterally. `noslip_iterations="2"` keeps
  otherwise stable physical grasps from artificial soft-contact creep while
  genuine low-effort slip remains physically detectable. The live pilot uses
  proprioceptive grasp verification plus fresh post-placement/push targeted
  perception, while the controlled fixture exercises visual pick verification
  and deliberate low-effort slip stress without inference delays. When a
  stacked object occludes its supporter, final live stack verification requires
  the target itself to be fresh and explicitly reuses the prior
  freshness-validated support geometry as carried-over to assert
  `on_top_of`/`supported_by`. CPU-only software rendering and host contention
  can transiently delay fresh camera frames or trigger independent-monitor
  wall-stale `joint_state`/`clock` e-stops during long multi-case sessions; the
  harness records every reset recovery/attempt and retries externally without
  changing safety thresholds (final frozen live pilot 5/5 cases after
  preserving 7 host-contention `ESTOPPED` attempts under that manifest). These
  are component validations, not full-system benchmark results.
- Perception final validation ran real pinned models via ROS actions on 40
  frozen development scenes; targeted/safety validation uses a smaller
  predefined set and real CPU inference. Detection precision remains modest
  (54.3%), some categories/occluded objects are missed, and model outputs are
  box-prompted 2D masks; 3D geometry is estimated separately from calibrated
  depth and carries explicit uncertainty. Best-effort camera topics can
  require evaluator observation-capture retries; 10/40 final scenes used 1–3
  retries before inference, and 12 earlier runner attempts are preserved as
  failures. Perception action latency is tens of seconds on CPU; bounded
  batches were used with external host thermal monitoring while WSL2 exposes
  no CPU temperature telemetry. SAM 2.1 emits a Transformers model-type
  warning while producing valid masks. These are component perception
  validations, not full-system autonomous benchmarks.
- Scene understanding is single-view: fully occluded objects/back faces/free
  space behind visible surfaces cannot be observed, yaw is unobservable for
  rotationally symmetric objects and modulo symmetry for cubes/boxes, semantic
  misses can appear as conservative unlabeled unknown obstacles, and visually
  identical exchanges cannot be reliably re-identified. CPU-only perception
  inference is slow (tens of seconds per scene), so `STABLE_AGED` planning
  freshness requires unchanged reset generation/joints/camera within age limits
  and emits explicit warnings. Under sustained host CPU saturation, the
  independent safety monitor can legitimately latch an e-stop on stale
  wall-clock streams; validation records every trip and performs explicit safety
  reset before motion. Offline artifact replay is non-authoritative for live
  planning. Scene validation uses development seeds only; held-out benchmark
  seeds remain untouched.
- Local symbolic-planning validation uses compact CPU-only models, strict
  schema-constrained structured output, and bounded repairs; generation latency
  is tens of seconds per call and depends on host CPU contention/model load.
  Deterministic instruction parsing covers supported symbolic patterns and
  rejects unsupported/unsafe requests rather than doing free-form parsing. The
  frozen development set has 46 cases/20 families (28 model-planned + 18
  deterministic-guard outcomes) with two compact models and separate
  calibration tuning; it uses synthetic/recorded scene graphs, not a live
  perception→planning loop, and preserved earlier failed/partial attempts
  (including the initial frozen-run attempt after exposing a constraint-field
  ambiguity in the compact prompt and abandoned `qwen3:4b` calibration). Held-
  out seeds remain untouched; no full-system benchmark claim is made. Planning
  outputs symbolic JSON only, does not execute skills/motion, and cancellation
  aborts the client socket while Ollama may still finish aborted CPU generation
  internally. Real-model ROS validation is a local bounded script, not CI.
- Optional GPU checks were not run: CUDA PyTorch is not installed; CPU-only
  profile validated. Interactive viewer failure is environment-specific (WSLg).
- Real model tests require downloaded weights (gitignored) and were run
  individually with bounded timeouts; intentionally excluded from CI. Real-model
  scene validation is a local bounded-batch validation script, not a CI suite.
- `py_trees_ros` and a dedicated Franka ROS description are unavailable in the
  current non-admin environment; documented as optional/future.
