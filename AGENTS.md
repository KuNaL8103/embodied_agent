# AGENTS.md — canonical agent instructions for `embodied_agent`

This is the persistent instruction and project-status file for coding agents.
Detailed explanations live in `docs/`; keep this file concise and current.

## Project objective

Training-free, language-guided autonomous robotic manipulation and planning using
MuJoCo, ROS 2 Jazzy, and pretrained foundation models (Franka Panda, local CPU
execution supported, optional local GPU). The complete system is built over 10
planned tasks; **Task 1 is complete**, Tasks 2–10 are planned.

## Non-negotiable constraints

- ROS 2 Jazzy, MuJoCo physics, Franka Panda from MuJoCo Menagerie, Ubuntu 24.04
  LTS, Python 3.12.
- Pretrained foundation models only: no RL, imitation learning, neural-network
  training, fine-tuning, or demonstration-dataset collection for training.
- No paid APIs, mandatory cloud services, or cloud GPU dependency. CPU-only
  execution must work; local GPU is optional and opt-in.
- No physical robot hardware required. Local LLM (Ollama/Qwen3) only.
- No hidden weld constraints or artificial live-scene attachments; no
  teleportation to simulate manipulation success; no privileged simulator object
  poses in autonomous perception, planning, or execution.
- The LLM never generates executable code, shell commands, raw actuator commands,
  or joint trajectories. All LLM plans undergo schema + deterministic semantic
  validation. Only supported catalog skills may be requested.
- Major components must be modular, independently testable, reproducible.
  Never fabricate test results, benchmark metrics, or push/CI results.
- Prefer direct MuJoCo, Mink, OMPL, TOPPRA integration. Do not add MoveIt 2 or
  `ros2_control` without a documented engineering requirement. Avoid redundant
  model pipelines/dependencies. Never break the OS, ROS installation, or
  unrelated projects. Never use `sudo pip`.

## Architecture decisions (details: docs/ARCHITECTURE.md)

- **D1** `sim_node` is the single live actuator owner (physics, stepping,
  rendering, trajectories, gripper, contacts).
- **D2** ROS simulation time: `/clock` from simulator; `use_sim_time`; wall-clock
  latency measured separately; arm holds safe pose during inference.
- **D3** Event-driven perception (task start, after actions, stale observations,
  failures, verification/recovery); inventory + targeted stages; no continuous
  camera-rate foundation-model inference.
- **D4** Motion planning uses an isolated MuJoCo planning model built from known
  static geometry, estimated object geometry/poses, and legitimate robot state;
  never mutates live sim; carried-object attachment only in planning model.
- **D5** ROS-independent reusable skill cores behind thin ROS action interface;
  catalog: reach, grasp, pick, place, push, stack, release, retreat.
- **D6** Deterministic ambiguity detection: clarify or safely reject; do not rely
  on the LLM alone.
- **D7** Privileged-state tiers: Tier 1 autonomous components (observations/est.
  geometry/proprioception), Tier 2 sim/control (physics/actuator feedback),
  Tier 3 independent evaluator (privileged, explicit `eval_mode` only).
- **D8** Reactive behavior-tree executive with verification, cancellation,
  bounded retries, targeted re-perception, alternative grasps, motion/high-level
  replanning, safe termination. `py_trees` verified; thin custom ROS bridge
  unless `py_trees_ros` is installed/verified.
- **D9** Spatial language in robot-base frame: +x forward/away, +y left, +z up;
  left/right = ±y; "in front of" = closer to robot; "behind" = farther.
- **D10** Depth `32FC1` metric meters aligned with RGB; document intrinsics,
  optical frame, extrinsics, invalid depth, optional noise/dropout. Prefer direct
  Image↔NumPy over extra `cv_bridge` ABI risk.
- **D11** Foundation-model/LLM inference must not block physics, control, safety,
  estop, or cancellation (isolated workers/callback groups; sequential GPU
  residency in `gpu_split`).
- **D12** Minimal dependencies (direct MuJoCo/Mink/OMPL; similarly TOPPRA
  selected over keeping both TOPPRA and Ruckig).

## Technology stack (verified Task 1)

Ubuntu 24.04.4 LTS (WSL2 verified), Python 3.12.3, ROS 2 Jazzy, MuJoCo 4.0.1,
Menagerie commit `c78175e250ba36b0c131b8886bdce64eb77bb22a`, Mink 1.4.0, OMPL
2.0.3, TOPPRA 0.6.11, Grounding DINO Tiny rev `a2bb814d…`, SAM 2.1 Hiera Tiny rev
`de431c40…`, Transformers 4.57.6, PyTorch 2.6.0+cpu, TorchVision 0.21.0+cpu,
Open3D CPU 0.20.0, Pydantic 2.14.4, py_trees 2.6.0, NumPy 1.26.4, SciPy 1.12.0,
Ollama 0.40.22 + `qwen3:1.7b` (Qwen3-4B tags verified; final choice Task 7),
pytest 8.4.2, Ruff 0.17.7. Optional CUDA requirement files exist but GPU
execution is not validated.

## Package responsibilities (`src/`)

- `embodied_interfaces` (ament_cmake/rosidl): v0 provisional msg/srv/action
  definitions (compiled).
- `embodied_sim`: MuJoCo simulation/scenario/robot interface/cameras/sim time/
  actuator ownership/isolated privileged eval interfaces.
- `embodied_motion`: kinematics, IK, planning scene, collision checking, motion
  planning, trajectory timing, safety monitoring.
- `embodied_perception`: Grounding DINO/SAM 2.1 integration, inference workers,
  image processing, detections/segmentation.
- `embodied_scene`: RGB-D reconstruction, localization, tracking, geometry,
  spatial relations, scene graph.
- `embodied_skills`: geometric grasp synthesis + reusable manipulation skills.
- `embodied_task_planning`: local LLM client, schemas, referring expressions,
  deterministic validation, plan repair.
- `embodied_executive`: behavior-tree execution, supervision, recovery,
  cancellation, outcome verification.
- `embodied_bringup`: launch files, config, visualization, future CLI; Task 1
  diagnostic `env_probe` node only.
- `embodied_eval`: independent/privileged evaluation, metrics, experiment runner,
  reporting.

All packages are scaffolds except compiled `embodied_interfaces` and the
diagnostic `env_probe`; do not add fake nodes or placeholder algorithms claiming
functionality.

## Build and test commands

```bash
./scripts/setup_env.sh            # CPU-only default; optional --torch cu124 (not yet validated)
source scripts/env.sh             # ALWAYS source before colcon build/test
./scripts/fetch_assets.sh
./scripts/download_models.sh
colcon build --symlink-install
ruff check .
ruff format --check .
pytest -m unit tests
colcon test
colcon test-result --verbose
pytest -m integration tests
./scripts/run_tests.sh --tier unit
./scripts/run_tests.sh --tier integration
./scripts/run_tests.sh --tier sim
./scripts/run_tests.sh --tier models
./scripts/run_tests.sh --tier all
```

Smoke scripts are `scripts/smoke/smoke_01…09_*.py`; evidence is written to
gitignored `artifacts/task_1/`. `./scripts/audit_env.sh` writes
`artifacts/env_audit.json`. GPU/thermal-heavy tests remain opt-in.

## Coding conventions

- Python 3.12, Ruff (line length 100, rules E/F/I/W/UP/B), `ruff format`.
- Use explicit units, frames, timestamps, status codes; prefer standard ROS
  messages where possible.
- Keep autonomous cores ROS-independent where practical; thin ROS wrappers.
- No secrets, tokens, personal paths, usernames, or machine-specific identifiers
  in tracked files/docs. No model weights, external assets, `.venv`, build
  artifacts, or `artifacts/` committed.
- Clear distinction between scaffolding and implemented functionality; update
  docs truthfully with measured numbers only.

## Git workflow

- Remote: `https://github.com/KuNaL8103/embodied_agent.git`.
- Default and active development branch: `main`.
- **All future development takes place on `main`.** Every successfully verified
  task must be committed and pushed directly to `origin/main`; routine
  development does not require pull requests.
- **README.md must be updated after every task** before committing and pushing.
- Preserve the existing `dev` branch (historical Task 1 branch) without deleting
  it; `dev` is not the active development branch.
- Never force-push, rewrite history, delete branches, bypass branch protection,
  or create another repository. Preserve unrelated user changes.
- Commit verified work with descriptive conventional commits; stage explicit
  paths only; inspect diff/status, secrets, weights, oversized files before
  committing.
- Task 10 creates the final stable release directly from `main`, without
  requiring a development-branch merge.
- CI: `.github/workflows/ci.yml` on `ros:jazzy-ros-base` runs on pushes to `main`
  (the historical `dev` trigger is retained); verify the remote workflow result
  on `main` before claiming CI green.

## Documentation rules

- **Mandatory README maintenance:** every future development task must update
  `README.md` before committing and pushing (status, features, stack,
  architecture, install/build/launch/usage, structure, tests, verified results,
  limitations, roadmap checklist, demos/diagrams). Each task commit includes its
  README updates. Never postpone README work to Task 10 and never advertise
  unimplemented functionality.
- Update `docs/ROADMAP.md`, relevant `docs/*.md`, `CHANGELOG.md`, and
  `AGENTS.md` status when task state changes. Keep `AGENTS.md` concise; details
  go in `docs/`. `CLAUDE.md` remains a minimal reference to this file.
- Maintain `docs/ARCHITECTURE.md` decision IDs D1–D12; record compatibility
  deviations, fallbacks, and limitations.
- Benchmark tables must remain `NOT RUN` until genuinely executed.

## Resource-safety rules

- CPU-first checks; run expensive smoke tests individually; bounded timeouts;
  clean up processes and release model resources after each test.
- Never load all foundation models into GPU memory simultaneously; `gpu_split`
  mandates one resident GPU model and release after inference.
- Monitor RAM and GPU memory; use temperature telemetry when available.
- CPU temperature telemetry is unavailable on the audited host; this does not
  imply safe temperatures. Prefer CPU-only validation; stop if thermal/memory
  conditions become unsafe; preserve evidence if interrupted.
- No benchmarking/stress workloads in Task 1.

## Privileged-state restrictions

- Autonomous packages (`embodied_motion`, `embodied_perception`,
  `embodied_scene`, `embodied_skills`, `embodied_task_planning`,
  `embodied_executive`) must never import `embodied_sim.privileged` or
  `embodied_eval`, reference ground-truth state, or use `/sim_eval/` / `/eval/`
  interfaces.
- `GetGroundTruth` service exists only in explicit `eval_mode` (implemented in
  later tasks). Exact object poses/identities/masks/success answers never feed
  autonomous planning/perception/execution.
- Static AST checks live in `tests/architecture/test_privileged_boundary.py`
  with isolated documented fixtures under `tests/fixtures/privileged/`. Extend
  with runtime ROS graph audits when nodes exist; do not claim static checks alone
  establish full runtime isolation.

## Current verified status

- **Completed:** Task 1 — repository initialization, environment audit,
  reproducible CPU-only environment and venv/ROS bridge, 10 ROS 2 package
  scaffolds, compiled v0 interfaces, architecture docs/decisions, environment/
  resource configs + validation tests, privileged boundary tests, benchmark
  architecture, 9 smoke tests all PASS, documentation, CI workflow.
- **Verified commands:** Ruff check/format, unit/integration/architecture tests,
  `colcon build`, `colcon test` (22 tests, 0 failures/errors), real CPU smoke
  tests 01–09, and GitHub Actions CI green on `dev` before Task 1 history was
  fast-forward migrated to `main` (runs 49868117667 and 49869050229). `dev` is
  preserved; active development is now directly on `main`. See `docs/TESTING.md`
  for actual counts/evidence.
- **Outstanding blockers:** None critical for Task 1. Optional/unresolved:
  GPU acceleration not validated; CPU thermal telemetry unavailable; WSLg GLFW
  interactive viewer timed out; `py_trees_ros` requires admin apt; no dedicated
  Franka ROS description package found; OMPL shutdown leak diagnostics;
  benchmark results NOT RUN.
- **Immediate next task:** Task 2 — MuJoCo Franka Panda simulation and ROS 2
  integration. Do not start Task 2 without a new instruction. Start by updating
  README per the maintenance rule and reading `docs/ROADMAP.md` Task 2.

## Mandatory task-completion protocol

1. Inspect repository/branches/status; preserve existing/unrelated changes.
2. Audit/reuse environment; never break OS/ROS/system Python; avoid `sudo pip`.
3. Implement the task scope only; keep components modular and honest.
4. Run formatting/lint, unit/interface/architecture tests, colcon build/test,
   and mandatory genuine smoke tests with bounded timeouts and evidence.
5. Diagnose failures at root cause; never weaken tests/suppress errors/fabricate.
6. Update README.md (mandatory), AGENTS.md status, docs/ROADMAP, CHANGELOG, and
   relevant technical docs with real measured results only.
7. Check hygiene: no secrets, weights, build artifacts, oversized files; explicit
   staging; review diff; no force-push.
8. Commit and push verified work directly to `origin/main` (no pull request
   required); verify remote SHA and actual GitHub Actions CI result on `main`;
   fix and re-verify if CI fails.
9. Report status (COMPLETE/PARTIAL/BLOCKED) with evidence; never mark incomplete
   work complete.
