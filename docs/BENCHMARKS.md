# Benchmark Architecture — embodied_agent

**Release v0.1.0 benchmark status: Smoke 12 executed (host-stall-dominated; see
section 18); corrected Smoke v2 live execution BLOCKED/PARTIAL (3 episodes,
9 not_run; final manifest 0 attempts); all larger profiles, cohorts, deferred
populations, ablations and held-out evaluation remain NOT RUN.**
Process-isolated headless rendering was implemented and verified offline/ROS
(section 19.5); a host-resource preflight then blocked a full-stack
stabilization retry, so no episodes were executed under the final refrozen
manifests. The repository defines the evaluation
architecture, profiles, disjoint splits, instruction families, metric
definitions, and planned ablations, and implements simulation/evaluation trace
utilities, versioned frozen manifests, a resumable bounded runner and
independent system-level evaluation. The frozen development Smoke 12 profile has
been attempted in bounded batches and aggregated honestly, with severe external
host-stall limitations; no other autonomous full-system benchmark episodes have
been executed. Simulation and motion-planning component measurements/validations are
reported separately in [TESTING.md](TESTING.md) and the README; they are not
full-system benchmark results. Motion-planning validations use controlled explicit obstacle/carry
fixtures and frozen development seeds, not perception-driven tasks. Perception
component validation uses frozen development scenes and independent evaluator
masks; manipulation-skill validation uses a disclosed controlled physical
fixture plus a fresh perception-driven live ROS pilot on development seeds;
local symbolic-planning validation uses a frozen 46-case/20-family development
set with independent symbolic metrics and real-model ROS action checks; none
are full-system benchmark or held-out evaluations.

Configuration files and benchmark infrastructure:

- `benchmarks/splits.yaml`: deterministic disjoint development/held-out seeds.
- `benchmarks/profiles/{smoke,standard,extended}.yaml`: episode profiles.
- `benchmarks/families/instruction_families.yaml`: 11 instruction families.
- `benchmarks/manifests/*.json`: versioned, deterministic, hash-bound frozen
  manifests validated by `embodied_eval.benchmark_manifest` (Smoke 12 executed; all larger suites NOT RUN).
  Earlier frozen manifests are preserved under
  `benchmarks/manifests/archive/` and `manifest_history.jsonl` when explicitly
  refrozen with `scripts/validation/benchmark_manifests.py write --replace`.
- `scripts/validation/benchmark_manifests.py`: manifest builder/freeze/verify.
- `scripts/validation/system_benchmark_runner.py`: resumable bounded runner.
- `embodied_eval.system_metrics`: independent system-level evaluation and
  explicit-denominator metric aggregation.
- `scripts/validation/system_qualification.py`: unified startup audit and
  bounded qualification invocation wrapper.

The preserved earlier frozen live-family manipulation manifest
(`artifacts/manipulation_skills/live_validation/manifest/frozen_manifest.json`,
80 development-seed episodes, hash
`a306bdac0d08fdebb79133daf2a5497a68ae17c20101850bbd4076836e901c80`) is
untouched. Its successor `benchmarks/manifests/physical_manipulation_consolidated_v2.json`
keeps the identical episode IDs, family counts (30 container with 16 cube/14
cylinder, 10 relative, 10 two-block stack, 10 three-block stack, 10 push, 10
low-effort slip stress) and development seeds, records the legacy reference and
requalification reason, and binds current software/config hashes.

## 1. Deterministic splits

| Split | Seeds | Count | Allowed use |
| --- | --- | --- | --- |
| Development | `1001`–`1060` | 60 | Functional validation, debugging, design decisions; smoke profile draws first 12 |
| Held-out | `9001`–`9100` | 100 | Held-out evaluation only; **must not be used for parameter tuning or design selection** |

The sets are explicit, deterministic, duplicate-free, and disjoint
(`tests/test_repository_structure.py` validates disjointness and counts).
Episodes must record their seed, profile, split, and instruction family. Any
future benchmark result must report sample sizes, failures, timeouts, and the
actual experimental configuration; missing/failed episodes remain in denominators
unless a documented protocol states otherwise.

## 2. Evaluation profiles (defined; Smoke executed, others NOT RUN)

| Profile | Episodes | Split | Families | Hardware note | Status |
| --- | --- | --- | --- | --- | --- |
| Smoke | 12 | Development | ≥6 | CPU-only capable | EXECUTED (host-stall-limited; see section 18) |
| Standard | 50 | Held-out | ≥10 | CPU baseline; GPU optional subject to profile | NOT RUN |
| Extended | 100 | Held-out | ≥10 (all 11 targeted) | Subject to measured hardware capacity and thermal/memory safety | NOT RUN |

## 3. Instruction families (11)

1. Single-object pick-and-place ("Pick up the red cube and place it inside the blue container.")
2. Spatially conditioned placement ("Move the yellow block to the left of the green block.")
3. Multi-object sorting ("Separate fruits from other objects.")
4. Size-based stacking ("Stack three blocks in descending order of size.")
5. Constraint-aware manipulation ("Clear the table without moving the cup.")
6. Obstacle-aware manipulation ("Remove objects obstructing the blue cube and then pick it up.")
7. Pushing ("Push the green block into the marked region.")
8. Cluttered environments
9. Previously unseen object arrangements
10. Ambiguous or impossible instructions
11. Failure injection and autonomous recovery

## 4. Metric definitions (Smoke 12 executed; larger suites NOT RUN)

Definitions specify numerator, denominator, and units so future results are
unambiguous. Unless noted, dataset is the intended episode set; failures and
timeouts are included in denominators.

| Metric | Definition (numerator / denominator / units) |
| --- | --- |
| Detection precision | True-positive detections matching task-relevant objects / all predicted detections, at an explicit IoU threshold; ratio (0–100%). |
| Detection recall | True-positive detections / all task-relevant ground-truth objects; ratio (0–100%). |
| Segmentation IoU | Intersection area between predicted mask and ground-truth mask / union area, per object; mean IoU and per-object values (0–1). |
| 3D localization error | Euclidean distance between estimated object position and independent reference position in meters; mean, median, p95 over localized objects. |
| Spatial relationship accuracy | Correctly inferred spatial relation triples (subject, predicate, object) / evaluated relation triples; ratio (0–100%). |
| Valid-plan rate | LLM plans passing deterministic schema and semantic validation / all plan attempts (including repairs unless stratified); ratio (0–100%). |
| Motion-planning success rate | Queries returning a collision-free validated trajectory within timeout / all planning queries; ratio (0–100%). |
| Grasp success rate | Attempted grasps achieving a stable geometric grasp as independently verified (no verified grasp) / attempted grasps; ratio. Must not count artificial weld/teleport success. |
| Placement success rate | Placements satisfying target object/relation/region and release conditions / attempted placements; ratio (0–100%). |
| Overall task success rate | Episodes satisfying completion criteria as judged by independent evaluator / all intended episodes; ratio (0–100%). |
| Collision frequency | Unintended robot/object collisions (count) per episode or per 1000 simulation steps; state denominator explicitly. |
| Constraint-violation frequency | Episodes with at least one violated instruction constraint / all episodes; ratio (0–100%) plus violations per episode. |
| Recovery attempt count | Number of initiated recovery actions per episode; mean and distribution (count). |
| Recovery success rate | Recovery attempts restoring progress/success / recovery attempts; ratio (0–100%). |
| Perception latency | Wall-clock seconds from perception trigger to validated detection/segmentation output; mean, median, p95, max. Measured separately from simulation time. |
| Motion-planning latency | Wall-clock seconds from request to returned validated path/trajectory; mean/median/p95/max. |
| LLM inference latency | Wall-clock seconds for local LLM request to complete schema-valid response; mean/median/p95/max; model/quantization/device recorded. |
| Total task execution time | Wall-clock seconds from accepted instruction to terminal success/failure/cancel/timeout, including inference and recovery; mean/median/p95/max. |
| Performance on unseen arrangements | Task success rate, localization error, and planning success on held-out/unseen arrangements vs development; ratios and errors as above, reported with sample counts. |
| CPU usage | Process/system CPU utilization (%) and CPU-seconds per episode; sampling interval and host configuration recorded. |
| RAM usage | Peak resident set size (MiB) per component/total and system available RAM; measurement method recorded. |
| GPU memory usage | Peak device memory allocated/used (MiB) per model/component and system total; reported only where GPU telemetry exists, otherwise NOT MEASURED. |

All latencies are wall-clock unless explicitly labeled simulation-time. Thermal
telemetry and memory measurements must be reported with availability/limitations.

## 5. Planned ablations (all NOT RUN)

| Ablation | Comparison | Safety/validity constraint |
| --- | --- | --- |
| Open-loop vs closed-loop execution | Same tasks/plans with and without feedback/outcome verification | Low-level safety stays enabled |
| Recovery disabled vs recovery enabled | Same seeded episodes with bounded recovery disabled/enabled | Safe termination remains |
| Unvalidated vs deterministically validated LLM plans | Structured plans bypassing only semantic validation vs full validation | Never bypass low-level safety; unsafe plans must be rejected before execution |
| Perception-derived localization vs privileged oracle localization | Same pipeline using perception vs explicitly labeled privileged oracle poses | Labeled as an oracle experiment for evaluation/diagnostic comparison only; never leak privileged state into autonomous pipeline |
| Direct collision-checked interpolation vs sampling-based OMPL planning | Same scenes/goals with direct interpolation (where collision-checked) vs OMPL | Collision safety enforced in both; motion-subsystem component comparison completed on 50 controlled obstacle development cases (see Section 7), while the full-system benchmark ablation remains NOT RUN |
| Development arrangements vs held-out arrangements | Same system/config evaluated on disjoint dev/held-out seeds | Held-out must not inform tuning |

## 6. Reporting rules

- Mark unexecuted benchmarks as `NOT RUN`; never populate result tables with
  placeholder or imaginary numbers.
- Every result must include profile, split, seed list, instruction families,
  sample size, failure/timeout counts, software/model revisions, resource
  profile, hardware, and actual configuration.
- Reference implementation cannot use privileged simulator state for autonomous
  perception/planning/execution; evaluator access is separated (D7).


## 7. Simulation and motion component measurements (not benchmark results)

The simulation integration includes locally measured component metrics
(physics throughput, real-time factor, control jitter, offscreen rendering
latency, camera publication rate/observation age, trajectory tracking,
gripper response, cancellation/e-stop latency, and controlled contact-physics
fixture outcomes). The motion subsystem additionally provides frozen-seed
component validation of FK/Jacobians, Mink IK (40/40 reachable), OMPL
RRT-Connect on 50 obstacle-free + 50 obstacle-containing cases (100% planning
and timing success), paired direct-interpolation comparison (direct baseline
50/50 on obstacle-free cases, then 0/50 direct vs 50/50 RRT on identical obstacle
cases), genuine ROS execution of all 100 final
plans (zero unintended contacts/collisions/safety escalations), carried-object
clearance and physical transport around an obstacle, controller-reference
timing limits, independent safety-monitor injection/cancellation/reset/stale
scenarios, and resource/lifecycle measurements. Detailed results, units,
sample sizes, definitions, frozen thresholds, and preserved earlier attempts
are documented in [TESTING.md](TESTING.md) Section 5, with per-case evidence
under gitignored `artifacts/motion_planning/`.

These are component validations on controlled explicit fixtures, not
autonomous task benchmark results: the behavior-tree executive is implemented
and bounded-qualified as a component (Section 12), the resumable benchmark
runner and independent system evaluator are implemented and unit/qualification
verified, local symbolic planning is validated as a component (Section 11), and
all benchmark profiles/metrics and full-system ablations above remain
**NOT RUN** except the host-stall-limited Smoke execution documented in Section
18. The motion-planning success/latency metric definitions in Section 4 remain
reserved for the unexecuted benchmark populations; development-seed controlled
or recorded-observation results must not be reported as held-out benchmark
performance. The frozen
Smoke 12 profile was subsequently executed in bounded batches (host-stall-
dominated; section 18); all larger benchmark profiles, cohorts, deferred
populations, ablations and held-out evaluation remain **NOT RUN**.

Independent evaluation tooling added alongside simulation includes canonical
scenario/configuration/physical-state hashing, scenario/episode identities,
versioned JSONL trace recording (`embodied_eval.trace`), interruption-safe
per-episode evidence preservation under `artifacts/simulation/`, resumable
bounded-batch recording support, and an evaluator-side client for the
eval-mode-gated `/sim_eval/get_ground_truth` service.

## 8. Perception component validation (not benchmark results)

The open-vocabulary perception subsystem was validated on 40 frozen development
scenes through genuine ROS `/perception/detect` actions with independent
evaluator instance masks rendered from exact camera-frame snapshots. Final
configuration/manifests were frozen before evaluation; held-out seeds
9001–9100 remain untouched. Detailed tables, latency/memory measurements,
targeted-query results, safety/concurrency checks, and preserved failed
attempts are in [TESTING.md](TESTING.md) Section 5 and the README.

Summary: 40/40 scenes completed `SUCCESS`; core recall@IoU 0.5 was 98.6% block
family, 100% cube, 94.4% rectangular block, 88.6% cylinder, 97.5% container;
overall detection precision 54.3%, recall 84.1%; matched mask IoU mean 0.970;
color conditional accuracy 97.3%; 0 final duplicates. Action wall latency mean
55.70 s (median 50.06 s, p95 86.24 s, max 119.71 s) on CPU-only hardware; worker
RSS ~2.0 GiB. These are component measurements on development scenes, not
full-system benchmark episodes; all benchmark profiles and ablations above
other than the executed Smoke 12 profile remain **NOT RUN**.

## 9. Scene-understanding component validation (not benchmark results)

`embodied_scene` was validated on frozen development seeds using calibrated
recorded RGB-D observations (explicitly labeled offline artifact replay for
measurement) and live ROS perception-to-scene-to-motion runs with
`eval_mode=false`. Independent evaluator metrics in `embodied_eval.scene_metrics`
derive localization/geometry/relation/unknown-obstacle ground truth separately
from privileged simulator state and never feed autonomous scene code. Offline
recorded-observation graphs are rejected by the motion service as authoritative
live planning scenes; live validation runs fresh real-model perception through
`/scene/update`, updates the isolated planning scene, plans with OMPL
RRT-Connect, executes through `FollowJointTrajectory`, and checks independent
safety/contact diagnostics.

Scene-understanding component validation on frozen development seeds (not
benchmark results):

- Calibration (3 compatible genuine observations): 3/3 success, 8/8 visible GT
  matched; XY error median 4.00 mm (target ≤10 mm), mean 3.21 mm, p95 5.08 mm,
  max 5.12 mm.
- Final 40-scene offline evaluation (provenance-verified recorded RGB-D,
  independent evaluator ground truth, frozen config/manifest hashes): 40/40
  scenes success; 219/238 visible physical GT matched (92.0%; visible 94.8%,
  partially occluded 69.2%); XY error mean 3.51 mm, median **4.04 mm**, p95
  6.48 mm, max 31.82 mm (three >20 mm outliers investigated); height error
  median 0.030 mm; dimension error median 4.69/6.00 mm; footprint IoU mean
  0.796; support accuracy 100%; 87 yaw-observable median error 1.25e-6 rad;
  spatial conditional accuracy 97.23% (3726/3832), precision 96.53%, 0
  contradictory relations; 20 unknown obstacle nodes, 0 false unknown, 19/19
  unmatched visible GT covered (100%), 10/10 obstacle-category GT
  collision-covered; downstream pipeline mean 0.887 s (median 0.744, p95 1.553).
- Live ROS validation (20 fresh development scenes, real pinned models,
  `eval_mode=false`, fresh `/scene/update` → planning-scene update → OMPL
  RRT-Connect → `FollowJointTrajectory`): 20/20 success, zero unintended
  contacts, `NOMINAL` safety, 20/20 stale/post-update plan `SCENE_CHANGED`
  rejections, runtime boundary clean; scene update mean 94.24 s (median 84.73,
  p95 161.02, max 195.30), downstream mean 5.32 s, planning mean 5.12 s,
  execution mean 0.788 s; process-tree peak RSS 4103.95 MiB; monitor wall-stale
  e-stop recoveries recorded explicitly.
- Tracking: synthetic 10/10 scenarios passed; genuine live 3-update sequence
  3/3 update success, persistent ID stability 1.0, 0 duplicate tracks.
- Offline perceived-scene planning study: semantic/container and unknown-obstacle
  direct-vs-RRT cases verified; offline replay rejected as authoritative live
  planning input.

Held-out benchmark seeds 9001–9100 remain untouched; all benchmark profiles
and ablations other than the executed Smoke 12 profile remain **NOT RUN**.

## 10. Manipulation-skill component validation (not benchmark results)

`embodied_skills` was validated on frozen development seeds with a disclosed
controlled physical fixture (exact fixture geometry, in-process MuJoCo contact
physics; explicitly not autonomous perception) and a fresh perception-driven
live ROS pilot using real pinned models, `eval_mode=false`, runtime
privileged-interface audits, and explicit operator safety-recovery logging.
The controlled fixture is not autonomous live validation, and the live ROS
evidence is a five-case pilot only; full-family live validation counts and independent per-family physical evaluation remain
outstanding. Held-out seeds 9001–9100 remain untouched; all benchmark profiles
and ablations other than the executed Smoke 12 profile remain **NOT RUN**.

Controlled fixture results (manifest hash
`dea242e51656fbde23a93a4ff9468b0e6225577d6407869d29c790b838449812`, 80
episodes, frozen thresholds, preserved attempts/probe/pre-fix runs, final rerun
after scene-relation hardening): **76/80
success (95.0%)**, all family thresholds met — pick/place container 29/30
(96.7% ≥80%), relative placement 10/10 (100% ≥80%), two-block stack 10/10
(100% ≥80%), three-block stack 10/10 (100% ≥80%), marked-region push 8/10
(80% ≥80%), low-effort slip stress 9/10 (90% ≥90%); all 80 episodes ended
`NOMINAL` with zero safety faults. The four failed episodes are reported with
typed outcomes: blocked short-cube `NO_GRASP_FEASIBLE` (pick/place and slip
seed 1003), a `PUSH_UNSATISFIED` displacement/lateral-tolerance miss (seed
1043, physical cube still contained in region footprint), and a push motion
`MOTION_PLAN_FAILED` joint-discontinuity rejection (seed 1050). Detailed
tables and fixed-issue provenance are in [TESTING.md](TESTING.md) Section 5
and the README.

Fresh perception-driven live ROS pilot (real pinned local models,
`eval_mode=false`, runtime privileged-interface audit; frozen manifest
`06fbeeca9bd77af8f9280641e45e106b6f8ce2ba4092ed2f6169b013cfc26358`): **5/5 cases
succeeded** — pick/place red cube into container (seed 1011, 363.88 s, 1 reset
recovery), pick/place blue cylinder into marked region (seed 1033, 293.37 s,
2 reset recoveries), relative `left_of` placement (seed 1049, 276.85 s, 0
recoveries), two-block stack (seed 1050, 249.74 s, 1 reset recovery; fresh
target plus explicitly carried-over support geometry asserted `on_top_of` and
`supported_by`) and marked-region push (seed 1052, 243.39 s, 0 recoveries).
All 9 executed skills returned `SUCCESS`; final safety was `NOMINAL` with zero
contact faults; before/after runtime ROS graphs contained no `/sim_eval` or
`/eval/` interfaces. Case wall mean 285.44 s (median 276.85, range
243.39–363.88); process-tree peak RSS 4592.69 MiB. Four reset recoveries
(0.41–0.45 s each) were logged for host-contention monitor stalls; preserved
evidence includes 80 attempt JSON files total (12 under the final manifest,
including 7 `ESTOPPED` failures retried with fresh stacks) and 17 superseded
case/manifest snapshots. Safety thresholds were not bypassed. Detailed tables
are in [TESTING.md](TESTING.md) Section 5 and the README. All full-system
benchmark profiles and ablations remain **NOT RUN**.

## 11. Local symbolic-planning component validation (not benchmark results)

`embodied_task_planning` was validated on a frozen development manifest of 46
instruction-scene pairs across 20 instruction families (26 explicit synthetic
fixtures plus 20 recorded-observation scene graphs; 28 expected executable
`PLAN` cases and 18 deterministic clarification/perception/infeasibility/unsafe
cases). Calibration used a separate 8-case split before the final manifest was
frozen with configuration, catalog, prompt-version, scene, and content hashes.
Two compact local CPU models were evaluated on the identical frozen manifest
with schema-constrained generation and at most two bounded repairs; the
independent evaluator in `embodied_eval.planning_metrics` re-simulates symbolic
effects and checks status/outcomes, goals, constraints, reference resolution,
safety content, invalid-plan acceptance, latency, and resources without
importing the planner.

| Model | Outcomes correct | Feasible plans | First-attempt semantic valid | Post-repair semantic valid | Wall mean / median / p95 / max (s) | Peak Ollama RSS (MiB) |
| --- | --- | --- | --- | --- | --- | --- |
| `qwen2.5:1.5b-instruct` | 43/46 (93.5%) | 25/28 (89.3%) | 28.6% | 89.3% | 31.3 / 29.5 / 86.7 / 141.8 | 2537 |
| `qwen3:1.7b` | 46/46 (100.0%) | 28/28 (100.0%) | 64.3% | 100.0% | 37.5 / 36.2 / 125.4 / 128.1 | 6138 |

Independent invalid-plan acceptance count: selected 0, comparison 0; security guard cases (0 non-catalog, 0 unsafe content for selected).

Calibration (8-case separate split tuned before freezing: 6 feasible + 1 clarification + 1 infeasible): `qwen2.5:1.5b-instruct` 8/8 correct, feasible 6/6, wall mean 49.3 s, peak RSS 1444 MiB; `qwen3:1.7b` 8/8 correct, feasible 6/6, wall mean 60.1 s, peak RSS 2633 MiB. `qwen3:4b` calibration took 168.3 s (success) and 448.2 s (failed after 2 repairs), peak RSS ~3174 MiB, min available ~3730 MiB and was unsuitable; its partial evidence is preserved and it was not run on the frozen set.

Real-model ROS validation (`task_planner_node`, `qwen2.5:1.5b-instruct`, digest verified, isolated ROS domain 93): **PASS** — `busy_and_scene_change_late_response`=pass, `missing_model`=pass, `model_preflight`=pass, `real_model_cancellation`=pass, `real_model_timeout_late_response`=pass, `real_schema_constrained_plan`=pass, `runtime_interface_boundary_audit`=pass, `stale_scene_precheck`=pass, `unavailable_server`=pass, `unsafe_instruction_boundary`=pass; real plan wall 94.7 s, timeout wall 1.6 s, cancel ack/result 0.07/0.10 s. Checks cover schema-constrained real generation/feedback/result fields, busy rejection, real `SCENE_CHANGED` late-result rejection, pre-generation stale version/freshness `STALE_SCENE`, request timeout and real cancellation with late-response discarding and immediate node responsiveness, deterministic unsafe/ambiguity guards, `OLLAMA_UNAVAILABLE`, `MODEL_UNAVAILABLE`, and runtime graph absence of execution/privileged interfaces.

Failed cases are preserved with raw model attempts; no accepted plan failed independent validation/safety checks.

Model/task-planning component results are not full-system benchmark episodes:
the planning node does not execute plans or sequence skills, the frozen set is
development data (held-out seeds 9001–9100 untouched), and all benchmark
profiles/ablations above other than the executed Smoke 12 profile remain
**NOT RUN**. Preserved evidence includes
calibration runs, raw outputs/attempts (including failures and earlier
attempts), resource samples, summary JSON, and real-model ROS validation
results under gitignored `artifacts/task_planning/`. Detailed tables are in
[TESTING.md](TESTING.md) and the README.

## 12. Behavior-tree executive component qualification (not benchmark results)

`embodied_executive` was exercised in bounded single-case live qualification
runs on CPU-only hardware with the selected local `qwen2.5:1.5b-instruct`
model (digest verified) and development seeds only. Each nominal case used
`eval_mode=false`, real MuJoCo simulation, real RGB-D perception/scene and
catalog skills; each fault case used evaluation-only transport proxies or the
`eval_mode=true` `/sim_eval/inject_fault` service with separate evaluator
metadata. Evidence is under gitignored `artifacts/executive/qualification/`.
Detailed per-case behavior, harness overrides and preserved attempts are in
[TESTING.md](TESTING.md) Section 5.

- **Nominal real-model flows (2/2 PASS):** seed 1012 pick/place container
  `SUCCESS` in 363.4 s (2/2 steps, zero recoveries, fresh scene v2 independently
  verified `inside`); seed 1049 relative placement `SUCCESS` in 418.5 s (2/2
  steps, fresh scene v2 independently verified `left_of`), following one
  preserved pre-completion host-pause `ESTOPPED` execution with zero skill
  dispatch recovered only by the disclosed bounded operator explicit reset and
  a clean second execution.
- **Evaluation-only fault scenarios (11/11 PASS scenario criteria):**
  corrupted plan rejected before skill dispatch then valid re-plan success;
  temporary perception failure recovered by bounded observation retry; stale
  scene rejected before motion with inventory refresh recovery; occluded and
  unreachable targets ended explicit `PERCEPTION_NEEDED`/`INFEASIBLE` without
  skill dispatch; schema-valid synthetic obstacle produced `NO_GRASP_FEASIBLE`
  with bounded refresh/alternative-grasp/symbolic-replan recovery; target and
  container plan-boundary displacement produced typed failures with bounded
  recovery/independent replan rejection; controlled lift grip opening produced
  genuine measured width slip (`0.0456 m`) with refresh/replan and re-grasp
  before safe terminal failure; physical intrusion into world-space
  `panda_link5` produced genuine `robot_object_contact` safety degradation and
  immediate `SAFETY_NOT_NOMINAL` stop without auto-clearing the e-stop; active
  skill cancellation returned `CANCELLED` with 0.0432 s ack, 5.7041 s
  request-to-result and 0.0 rad/s post-cancel joint velocity.
- **Resources/limits:** fault-case wall times 106.1–236.4 s; minimum system
  available memory 3,139 MiB; peak load1 15.26; 4,695 resource samples; CPU
  thermal telemetry unavailable in WSL2. Attempt snapshots (43 total, including
  30 superseded/failed earlier attempts and fixed harness defects) are
  preserved per case. This is bounded development-seed component evidence, not
  a randomized population or full-system benchmark; the frozen 80-episode
  manipulation-family cohort remains deferred/NOT RUN, held-out seeds
  9001–9100 remain untouched, and all full-system benchmark profiles and
  ablations remain **NOT RUN** (except the executed Smoke 12 profile; section 18).

## 13. Versioned frozen benchmark manifests (frozen; Smoke executed, larger profiles NOT RUN)

Each manifest declares manifest ID/version/schema version, suite/profile,
declared families/minimum counts, episode count, software/config hash maps and
required hash bindings, split seed reservations, artifact locations, default
retry policy, and per-episode stable ID, suite/profile/family, development or
held-out split, seed, scenario/configuration, natural-language instruction or
structured target specification, experimental conditions (including
evaluation-only fault-injection protocol where applicable), independent
evaluation criteria, deadline, retry policy, expected artifact location and
case kind (`benchmark`, `qualification` or `calibration`). Manifest hash is the
SHA-256 of canonical JSON excluding `manifest_hash`; validation rejects missing
fields, duplicate IDs, split/seed overlap or out-of-range seeds, invalid
family/profile relationships, tampered hashes, incompatible hash bindings and
held-out episodes in development execution mode. Freezing archives any prior
manifest before writing a replacement; it is never silently overwritten.

| Manifest file | Suite/profile | Episodes / families | Manifest hash (final state) |
| --- | --- | --- | --- |
| `physical_manipulation_consolidated_v2.json` | consolidated physical manipulation successor (`default`, development) | 80: 30 container (16 cube/14 cylinder), 10 relative, 10 two-block, 10 three-block, 10 push, 10 slip | `92014743ebc4a49c4311413d1cc8f7356ea6347017fcd33fe9458bee648d21d2` |
| `full_system_instruction_smoke_v2.json` | corrected full-system instruction (`smoke`, development) | 12 development episodes (1001–1012), all 11 instruction families, protocol-validated | `e4c7ebd68f18c0532a4c64d896c2297fed604b62e796025f030a3b4dc507e4c8` |
| `full_system_instruction_standard_v1.json` | full-system instruction (`standard`, held-out) | 50 held-out episodes (seeds 9001–9050), 11 families; nested first-50 subset of Extended | `b303eea16ca91d901da538676d2762d2f2da689a3b64af4ce9ecfe6f9def6c79` |
| `full_system_instruction_extended_v1.json` | full-system instruction (`extended`, held-out) | 100 held-out episodes (seeds 9001–9100), 11 families | `bee41d3e5560ffbc0b5b303d81b9bf4045ef2087cb8d77af94fcc5feb73f4ba4` |
| `deferred_nominal_population_v1.json` | deferred nominal instructions (`default`, development) | 20 distinct development episodes (1041–1060), no fault injection, 9 families | `c3bb808d618d833d39c199ead2dccf7ef74dd8751ccaa333f69bce64a41c1cdb` |
| `deferred_fault_population_v1.json` | deferred repeated fault scenarios (`default`, development) | 33: 11 fault scenarios × 3 repetitions, evaluation-only metadata | `ce433d44ff5b6d90d70b3085e25e4d4d027c7597d25361f6968cfd35a2709382` |
| `ablations_v1.json` | ablation configurations (`default`, development) | 22 development-seed episodes across 6 ablation configurations/11 arms | `1ef3218dfeeb741ad656c386b06d83842ad0302a95211c4620f3b58cbb2ccd9f` |
| `system_integration_qualification_v1.json` | bounded integration qualification (`default`, development) | 1 qualification episode (seed 1012, `basic_pick_place`, `eval_mode=false`, public fresh scene-graph evaluation, max 1 attempt) | `e27d7917948a8c90967cc5cb9d585d60871a2cf18359ecf6dbc3222cbca5fe11` |

**Manifest seed audit.** Standard uses held-out seeds `9001`–`9050` (50
episodes); Extended uses `9001`–`9100` (100 episodes). Standard is a nested
subset of Extended: every Standard seed is present in Extended with the same
family, instruction, scenario and configuration; Standard simply stops at
`9050`. Both are separate frozen manifests with distinct manifest IDs/hashes
and both are rejected in development execution mode. No held-out seed
(`9001`–`9100`) has been executed or consumed by any run, artifact or manifest
qualification; all held-out evaluation remains **NOT RUN**. The Smoke 12 profile
was subsequently executed in bounded batches (section 18). The bounded
unified-system qualification uses development seed `1012`
(`basic_pick_place`, instruction "Pick up the red cube and place it inside the
blue container.", `eval_mode=false`,
`independent_evaluation_mode=public_scene_graph_fresh_observation`, committed
planner model `qwen2.5:1.5b-instruct`).

Earlier manifest hashes from each explicit refreeze are preserved in
`benchmarks/manifests/archive/` and `manifest_history.jsonl`. Held-out seeds
9001–9100 remain untouched/reserved; `full_system_instruction_standard_v1` and
`extended_v1` are rejected in development execution mode and require explicit
`--execution-mode held_out_evaluation`. The original full-system Smoke profile
was executed under manifest hash
`b4395f69a61cdfd8e867d81d5f4722ed6063354cfde00ce6ce68c06717727cde` (software
`0283d887…`, config `6aaa1a5c…`) and is preserved in `archive/`; its later
refrozen v1 hash `88209efb34a51b2a18cfc145df4d0ae3d16ff9874b9b48dbd00955bdffcbc9b5`
is also archived. Corrected Smoke v2 (`full_system_instruction_smoke_v2`,
manifest version 2) supersedes v1 with explicit per-seed protocol corrections,
evaluation-mode metadata and required fault-probe invocation accounting; its
exact field-level differences from both preserved v1 manifests are recorded in
`benchmarks/manifests/archive/smoke_v1_to_v2_field_diff.json`. The current
table hashes reflect the committed runtime profile, thread caps, protocol
validator and evaluator/accounting changes; standard/extended/deferred/
physical/ablation/qualification episode definitions are unchanged apart from
hash rebinding.

**Static protocol validation.** `scripts/validation/benchmark_protocol_validation.py`
validates corrected Smoke v2 during build/freeze/verify without launching the
stack. It checks scenario/seed generation, selector/object/protected-object/
destination/region existence and uniqueness, instruction parser support and
attribute/color/relation consistency, criteria/instruction family alignment,
pre-satisfied initial goals, expected-status/classification consistency,
required evaluation-mode metadata, fault-probe triggerability and invocation
rules, and documented cross-profile seed overlaps. Running it against the
preserved executed Smoke v1 manifest reproduces the documented defects
(pre-satisfied goals for seeds 1002/1007, unsupported instructions for seeds
1003/1006/1008/1009, size-order/two-block criteria mismatch for 1004, missing
green-cylinder reference/protected object for 1005, missing physical selectors
for 1006, selector/scene mismatch for 1009, missing fault-probe invocation rule
for 1011 and missing evaluation-mode metadata). Cross-profile seed overlaps
(Standard nested in Extended; development-seed reuse across Smoke v2,
qualification, physical cohort, deferred nominal/fault and ablations) are
explicitly registered and audited; an undocumented overlap fails validation.
Other frozen profiles were not modified or executed in this revision.

## 14. Resumable runner and accounting rules (runner verified; Smoke 12 executed, larger suites NOT RUN)

`scripts/validation/system_benchmark_runner.py` extends the existing
live-validation/qualification tooling and supports suite/profile/family/episode
selection, bounded batches (hard maximum 3, default 1), `--dry-run`,
`--list-pending`, `--resume`/`--no-resume`, explicit `--retry-failed` and
`--force`, config/software hash verification and compatibility checks on resume,
unique attempt records/run directories under
`artifacts/benchmarks/runs/<manifest_hash>/`, immediate checkpointing, and
`list`/`summary`/`run`/`preflight` commands. Explicit `--force` permits
requalifying an incompatible old-manifest record under the current manifest
while preserving every older attempt file.

Before launching a live episode the runner records host preflight evidence
(available/total RAM and swap, load/runqueue, `/proc/pressure/cpu`, stray
autonomy/harness/ROS-daemon processes, local Ollama process placement and
loaded models, thermal telemetry availability, and a bounded per-CPU scheduler
canary) and stops without launching when the host is clearly overloaded.
Runtime tuning is explicit via the committed `config/benchmark_runtime.yaml`
profile plus `--auxiliary-cpus`, `--safety-core-placement` (`auto`, explicit
CPU or disabled), `--ollama-cpus` and `--ollama-nice`; the unified launch
reserves a safety CPU for simulator physics/state and the independent monitor
when at least eight logical CPUs are available, pins auxiliary nodes away from
it and applies `nice` priority. The runner propagates single-thread
BLAS/OpenMP/OpenCV caps and `LP_NUM_THREADS=2` to the unified launch, fault
proxies and CLI, passes `planner_num_thread` from `config/planning.yaml`,
warms the local Ollama model with explicit CPU-only options and re-applies
Ollama affinity/nice after model load, and records actual process-tree
affinity/nice/thread counts, per-CPU utilization and `/clock`,
`/joint_states`, `/tf` arrival-gap evidence. A lightweight in-run
scheduler-gap monitor records host-stall evidence; readiness failures are
categorized (`HOST_SCHEDULING_STALL`, `SAFETY_LATCHED`, `READINESS_TIMEOUT`,
`STARTUP_RACE`, `CODE_FAILURE`, `FAULT_PROBE_NOT_INVOKED`, `OTHER`) and fail
promptly on a safety latch with actual safety/monitor state, active faults and
blocking reasons instead of waiting out the full timeout.

Operator safety resets are never performed by the executive or ordinary
benchmark runs. For the bounded unified-system qualification only, an explicit
`--qualification-mode --allow-startup-operator-reset` invocation may use the
qualification startup recovery helper for at most one explicit operator reset
during startup readiness (before any instruction is submitted) after a
verified external host-pause monitor latch, only after confirming the robot is
stationary, the skill server is idle with an `EMPTY`/`RELEASED`/`LOST` holding
state, and the executive has no active task. Every latch and reset is recorded
in the attempt record; resets are never allowed during active instruction or
motion.

Accounting is explicit:

- Scheduled denominator = every episode in the frozen manifest; missed/failed/
  timed-out/interrupted/cancelled/safety-stopped/error episodes remain in
  denominators.
- First-attempt outcomes count once per episode and are reported separately
  from retry outcomes and final outcomes; failed attempts are preserved and
  never overwritten or replaced with easier cases.
- Attempt records are compatible only when recorded `manifest_hash`,
  `required_software_hash`, `required_config_hash` and
  `required_software_version` match the current manifest; otherwise the episode
  is marked `requalification_required` and skipped rather than silently mixed.
- Operator reset events are recorded explicitly; the executive and ordinary
  runner never auto-clear e-stops or perform operator resets, and any
  qualification-only startup operator reset is recorded separately and never
  silently improves the first-attempt success rate.
- Independent outcome categories are enforced: `task_success` (genuine
  independent physical manipulation/state change), `clarification_or_rejection`
  (valid safe refusal/clarification), `fault_handling_success` (intended fault
  probe invoked and recorded, with independent physical success or safe
  handling), `infrastructure_interruption` (host stall/readiness/timeout/
  cancellation/crash/operator reset/fault probe not invoked),
  `invalid_benchmark_case` (pre-satisfied goal or missing required state
  change) and `task_failure`. First-attempt and retry category counts are
  reported separately, and conditional task-success denominators exclude
  infrastructure/invalid cases.
- Evaluation-only fault-injection metadata is recorded separately from task
  success; safe rejection or explicit safe failure after fault injection is
  valid fault-handling behavior but is not counted as a successful
  manipulation/task outcome. A configured fault probe that was never invoked
  is classified as infrastructure interruption, never fault-handling success.
- A partial run is never reported as a complete benchmark; the aggregate
  summary is `NOT_RUN` with zero evaluated episodes, `PARTIAL` while scheduled
  episodes remain unrun, and `COMPLETE` only when all scheduled episodes have
  terminal compatible records.

Commands: `python3 scripts/validation/system_benchmark_runner.py list --manifest
<path> --pending --json`, `... run --manifest <path> --dry-run --max-episodes 1`,
`... run --manifest <path> --max-episodes 1` (bounded batch), `... run ...
--resume --retry-failed --max-episodes 1`, `... summary --manifest <path>`.

## 15. Independent system-level evaluator and metric denominators

`embodied_eval.system_metrics.evaluate_system_episode` supports two independent
evidence modes and never supplies data to autonomous nodes:

- `evaluator_ground_truth` (explicit `eval_mode=true` tooling): consumes
  evaluator-only `GetGroundTruth` snapshots, optional sampled ground-truth
  trace, public executive results/traces, skill outcomes, safety status,
  resource samples and fault-injection metadata;
- `public_scene_graph_fresh_observation` (`eval_mode=false`): consumes a fresh
  post-instruction public scene graph from `/scene/get_graph` (or a fallback
  evaluator-requested public `/scene/update` if the latest graph is not fresh
  or planning usable) and independently checks target/container selection,
  geometry validity, target footprint containment in container interior,
  on-floor height, `inside` relation assertion and final safety state via
  `embodied_eval.public_scene_metrics`. Records explicitly mark
  `privileged_ground_truth_used=false` and never create or query `/sim_eval/*`
  interfaces.

In both modes it records separately:

- autonomous self-report: claimed success, terminal status/error code, goal
  verification status/verified flag, skill claimed success, trace ID/path;
- independent physical/task outcome: `evaluate_episode` results from
  `embodied_eval.manipulation_metrics` over evaluator ground truth
  (container pick/place, relative `left_of`, two/three-block stacks, marked
  region push, held-slip stress), protected-object constraint checks and
  required independent checks; `independent_task_success` is authoritative for
  task success and is never overridden by self-reported success;
- expected-outcome satisfaction separately: ambiguous/impossible instructions
  may be validly clarified/safely rejected (`safe_termination=true`) but remain
  `task_success=false`; evaluation-only fault handling may be valid safe
  handling without task success unless independent physical success occurred.

`aggregate_system_metrics(records, manifest=..., scheduled_episode_ids=...)`
computes explicit numerator/denominator pairs:

- End-to-end rates over all scheduled episodes: final task success, first-attempt
  task success, final/first expected-outcome satisfied, safe termination,
  not-run, timeout, interrupted, cancelled, safety-stopped, failed and success
  counts, broken down by split and family with scheduled and evaluated
  denominators. Missing episodes are not dropped.
- Conditional rates over episodes where applicable: grasp/lift success
  (independent `physically_lifted`), transport success (`transported`),
  placement success (placement checks), stacking success (stack checks), push
  success (displacement/containment/lateral checks), valid-plan rate (valid
  plans / plan attempts including repairs), plan-repair episode/attempt rates,
  skill execution success, constraint-violation frequency, recovery attempts
  and recovery success rate (`successful recoveries / recovery attempts`),
  motion-planning success (when skill outcomes expose planning fields),
  contact/collision fault frequency per scheduled and evaluated episode, and
  latency statistics (mean/median/p95/max) for total task, perception, planning/
  LLM, plan validation, scene refresh and skill execution. Resources report
  peak CPU/tree CPU, tree RSS, minimum available RAM, load1 and GPU memory only
  where supplied (otherwise `NOT_MEASURED`; CPU thermal telemetry is unavailable
  in WSL2). Integrated perception/segmentation/localization metrics are reported
  only when supplied/measured; otherwise `NOT_MEASURED`.

Every rate contains `numerator`, `denominator`, `value`; no metric value is
fabricated when the denominator is zero (null) and unexecuted benchmarks remain
`NOT_RUN`.

## 16. Ablation configurations (defined in `ablations_v1.json`; all NOT RUN)

| Ablation configuration | Arms | Enforcement |
| --- | --- | --- |
| `recovery_enabled_vs_disabled` | `recovery_disabled`, `recovery_enabled` | Safety/safe termination always intact |
| `closed_loop_verification_enabled_vs_disabled` | `verification_disabled`, `verification_enabled` | Mandatory safety/preconditions never disabled; unverified results labeled `SKIPPED_UNVERIFIED` |
| `validated_plan_boundary` | `validated_plan`, `unvalidated_plan_rejected_analysis` | Non-executing symbolic boundary only; unvalidated plan execution forbidden |
| `localization_source` | `perception_derived_localization`, `privileged_oracle_evaluator_only` | Privileged oracle is evaluator-only and cannot reach robot execution or ordinary autonomy |
| `motion_planning_backend` | `direct_collision_checked_interpolation`, `sampling_based_ompl` | Collision checking required in both arms |
| `arrangement_split` | `development_arrangements`, `held_out_arrangements` | Held-out arrangements gated behind explicit held-out evaluation mode |

Manifest validation rejects ablation definitions that disable safety, execute
unvalidated plans or exempt the privileged oracle from evaluator-only isolation.

## 17. Bounded integration audit and qualification status (not benchmark results)

- Unified startup audit (`scripts/validation/system_qualification.py
  startup-audit`, default `eval_mode=false`, development seed 1013, ros domain
  93): **PASS**. All nine nodes present (`sim_node`, `safety_monitor_node`,
  `motion_service_node`, `perception_node`, `scene_node`, `skill_server_node`,
  `task_planner_node`, `executive_node`, `system_readiness_node`);
  `/system/ready` latched (20.4 s from preflight start including the 5 s
  scheduler canary; 27.2 s total audit wall); safety/monitor `NOMINAL`;
  zero privileged services/topics and zero autonomous privileged clients; clean
  shutdown and zero remaining autonomy processes.
- Bounded end-to-end instruction qualification using the unified launch and
  instruction CLI: **COMPLETE / PASS** on development seed 1012,
  `basic_pick_place`, real local `qwen2.5:1.5b-instruct`, `eval_mode=false`,
  manifest hash `03a55da6…` (1 authoritative fresh attempt, 461.5 s episode
  wall, 404.9 s CLI wall). All qualification checks passed: readiness nominal
  with no operator resets or startup latches; autonomous status `SUCCESS` with
  verified fresh goal (`inside(scene_obj_0004->scene_obj_0003)`, scene version
  2, `STABLE_AGED`, planning-usable); independent evaluation from the fresh
  post-instruction public scene graph (`privileged_ground_truth_used=false`,
  `public_scene_graph_usable=true`, target footprint inside container interior
  within `10 mm`, target bottom within configured container floor tolerance,
  `inside` relation `ASSERTED`); final safety `NOMINAL` with zero contact
  faults; trace and `/bt/snapshot` present; zero fault-injection proxies; zero
  privileged services/topics and zero autonomous privileged clients before,
  after and at final audit; clean shutdown with no remaining autonomy
  processes. Host scheduling stalls (per-CPU scheduler monitor max gap 3.68 s,
  22 logged simulator slow/gap events) were recorded honestly but did not
  cause a safety latch on the successful attempt. Prior bounded attempts are
  preserved under gitignored `artifacts/system_integration/qualification/`:
  attempts 1–2 timed out during startup after host-pause monitor latches, and
  attempt 3 submitted the instruction but stopped safely (`ESTOPPED`) on a
  host-pause `joint_state_stale` monitor latch during initial perception; its
  independent public-scene evaluation correctly reported target not yet inside
  container and non-nominal final safety. A preflight check blocked one noisy
  host window before the successful attempt without launching or consuming an
  attempt. These bounded qualification results are **not** benchmark episodes or benchmark
  results. The Smoke 12 profile was subsequently executed (section 18); all
  larger benchmark profiles, cohorts, deferred populations, ablations and
  held-out evaluations remain **NOT RUN**, and held-out seeds 9001–9100 remain
  untouched.

## 18. Full-system Smoke 12 benchmark execution results

**Status: executed on the frozen development Smoke profile; results are severely
host-stall-limited and are not a manipulation reliability estimate. All other
benchmark suites remain NOT RUN.** Executed manifest:
`full_system_instruction_smoke_v1`, manifest version 1, schema version 2,
`manifest_hash=b4395f69a61cdfd8e867d81d5f4722ed6063354cfde00ce6ce68c06717727cde`,
software hash `0283d8874daf7591266e6dd11a13901d980df7c3d5f2866ac0483dd8750f9c9b`,
config hash `6aaa1a5c5f73d7e4388aca97eed82538a869bed8eb60595ed3055ccb575a5b49`
(preserved in `benchmarks/manifests/archive/`). The last refrozen v1 Smoke
manifest hash (also preserved in the archive) is
`88209efb34a51b2a18cfc145df4d0ae3d16ff9874b9b48dbd00955bdffcbc9b5`
(same episode content/seeds/criteria; software hash `a8235f82…` after
post-execution evaluator/runner reporting/metadata fixes; config hash unchanged;
v1 was later superseded by corrected Smoke v2 in section 19).
Episodes: 12 development seeds `1001`–`1012` (no held-out seeds), all 11
instruction families (`single_object_pick_place` twice), `cpu_only`, committed
planner `qwen2.5:1.5b-instruct`, 1500 s deadline, retry policy
`max_attempts=2`, `retry_on=[timeout, interrupted, error]`,
`operator_reset_policy=never_auto_reset`; frozen config declares
`eval_mode_for_independent_evaluation=true` for evaluator-only ground truth
(no privileged clients on autonomous nodes; autonomous decisions never consumed
privileged data). Expected classifications: 10 `task_success`, 1
`safe_refusal_or_clarification` (seed 1010), 1 `fault_handling` (seed 1011,
evaluation-only temporary perception fault proxy).

### 18.1 Execution and accounting

- **Attempts:** 12/12 scheduled first attempts plus 6 allowed one-time retries
  for pre-instruction infrastructure failures (seeds 1003, 1006, 1008, 1010,
  1011, 1012) = **18 preserved attempt records**. All 12 scheduled episodes have
  terminal compatible records (`complete=true`, `aggregation_status=COMPLETE`,
  `evaluated=12`, `not_run=0`); no attempt overwritten. Runs used 1-episode
  bounded batches, cooldowns, and 31 preflight reports (18 passed, 13 blocked
  by host-stall canary without consuming an attempt). Evidence is under
  gitignored `artifacts/benchmarks/runs/b4395f69…/` and
  `artifacts/benchmarks/preflight_sessions/`.
- **Outcome counts (first attempt and final identical counts):**
  `success=1` (8.33%), `failed=7` (58.33%), `error=3` (25.0%),
  `safety_stopped=1` (8.33%); `timeout=0`, `interrupted=0`, `cancelled=0`,
  `safe_termination=0`, `not_run=0`. First-attempt/final independent task
  success = 1/12 (8.333%); first/final expected-outcome satisfied = 1/12
  (8.333%). Retry outcomes: 3 `error`, 3 `failed`, 0 successes; no retry
  reached instruction submission.
- **Execution caveats:** 6/12 first attempts submitted instructions to the
  executive (seeds 1001, 1002, 1004, 1005, 1007, 1009); 6/12 never reached
  submission due external host-pause readiness/startup latches (1003, 1006,
  1008, 1010, 1011, 1012), exhausting their frozen 2-attempt budgets. Zero
  skill steps executed across all 18 attempts; zero contact/collision faults;
  zero operator resets; zero auto-cleared e-stops. Host scheduling stalls were
  recorded on 18/18 attempts (17/18 per-CPU scheduler global stalls; max gap
  4.7431 s; 238 scheduling-gap log events; 149 slow-phase events). Ten final
  episodes have primary structured failure category `HOST_SCHEDULING_STALL`
  (1001, 1003, 1005, 1006, 1007, 1008, 1009, 1010, 1011, 1012), one has
  `OTHER` primary with secondary `HOST_SCHEDULING_STALL` (1004), and seed 1002
  has no safety/failure latch.
- **Per-family final results:** `spatially_conditioned_placement` 1/1 task
  success (pre-existing relation caveat below); every other family 0/1
  success; `single_object_pick_place` 0/2 success. All families evaluated 1/1
  (single pick/place 2/2); per-family failures are `failed`, `error` or
  `safety_stopped` as in the episode table.

| Family | Seed | Attempt 1 outcome | Retry outcome | Independent result / final safety | Wall (s) |
| --- | ---: | --- | --- | --- | ---: |
| single_object_pick_place | 1001 | `safety_stopped` (valid plan 1 repair; host-pause ESTOPPED before skills) | none | container checks false; `ESTOP` | 446.665 |
| spatially_conditioned_placement | 1002 | `success` record; autonomous `PERCEPTION_NEEDED` (0 steps) | none | independent `left_of` true from pre-existing initial relation (no target motion); `NOMINAL` | 517.035 |
| multi_object_sorting | 1003 | `failed` (CLI `SYSTEM_NOT_READY`, host latch; no instruction) | `error` (startup host latch) | no evaluation; `ESTOP` | 211.435 / 75.606 |
| size_based_stacking | 1004 | `failed` autonomous `INFEASIBLE` (object not manipulable: shape/semantic mismatch) | none | independent two-block-stack false; `NOMINAL` | 292.910 |
| constraint_aware_manipulation | 1005 | `failed` autonomous `PERCEPTION_NEEDED` (missing green cylinder) | none | container checks false + missing protected selector; `ESTOP` host stall | 432.052 |
| obstacle_aware_manipulation | 1006 | `error` (startup host latch) | `error` (startup host latch) | no evaluation | 73.634 / 95.322 |
| pushing | 1007 | `failed` autonomous `PERCEPTION_NEEDED` (marked-region perception) | none | independent push false (`target_displaced=0`); `ESTOP` host stall | 367.447 |
| cluttered_environments | 1008 | `error` (startup host latch) | `error` (startup host latch) | no evaluation | 80.772 / 96.565 |
| unseen_object_arrangements | 1009 | `failed` autonomous `INFEASIBLE` (unsupported attribute `next`) | none | independent selector error (green cylinder missing); `ESTOP` host stall | 358.840 |
| ambiguous_or_impossible_instructions | 1010 | `error` (startup host latch) | `failed` (CLI `SYSTEM_NOT_READY` host latch; no instruction) | no valid refusal evaluation; `ESTOP` | 96.775 / 213.352 |
| failure_injection_and_recovery | 1011 | `failed` (CLI `SYSTEM_NOT_READY` host latch; fault proxy ready, never invoked) | `failed` (same pre-instruction host latch) | independent container checks false; `ESTOP`; 0 injection metadata | 248.560 / 213.996 |
| single_object_pick_place | 1012 | `failed` (CLI `SYSTEM_NOT_READY` host latch; no instruction) | `failed` (same pre-instruction host latch) | independent container checks false; `ESTOP` | 236.080 / 213.574 |

### 18.2 Aggregate metrics and denominators

- Primary denominators: scheduled 12, evaluated 12, not_run 0, attempt records
  18; episodes with retries 6, retry attempts 6 (outcomes `error=3, failed=3`,
  first-failed-then-success 0).
- Conditional evaluator check rates (explicit denominator; interpret with
  caveats): conditional task success 1/12; constraint violation frequency 1/9;
  contact fault frequency 0/12 (0 contact faults); grasp/lift success 0/4;
  transport success 0/4; placement check success 2/7 (seed 1002 pre-existing
  `left_of`, seed 1007 pre-existing region containment; neither involved
  manipulation); stacking success 0/1; push success 0/1; valid plan rate 1/1
  (seed 1001's validated 2-step plan with 1 repair; stopped before execution);
  plan attempt total 12, repair attempts total 1 (plan-repair attempt rate
  1/12 = 0.083333); plan-repair episode rate 1/1; skill execution success rate
  null denominator 0; motion-planning success rate null denominator 0;
  recovery attempts total 0, recovery success rate null; fault-injection
  metadata episodes 0, safe-termination 0, task-success 0; operator resets 0;
  auto-cleared e-stops 0. `host_pause_failed_episodes=10` (primary structured
  category).
- Latency breakdown (evaluator metrics; seconds; applicable records):
  perception mean 200.63 / median 195.51 / p95 253.73 (n=6); scene refresh mean
  286.24 / median 273.65 / p95 449.29 (n=6); planning/LLM mean 36.45 / median
  1.12 / p95 213.51 (n=6; planner call only in seed 1001); total task wall mean
  256.91 / median 254.86 / p95 451.11 (n=9). Full attempt walls ranged
  73.6–517.0 s; preflight/readiness timings are recorded per attempt.
- Resources (9 final evaluated attempts with samples): peak tree RSS max
  5119.62 MiB (mean 3959.84, median 4516.05); minimum available memory minimum
  3216.3 MiB (mean 3948.82); peak load1 max 13.995 (mean 8.489, median 7.862);
  peak tree CPU max 11.57 cores (mean 6.93); GPU memory NOT_MEASURED (CPU-only,
  no CUDA/GPU). Preflight available memory ~7.7–7.9 GiB; Ollama server pinned
  CPUs 1–7 nice 10, model digest verified and unloaded after episodes; CPU
  thermal telemetry unavailable in WSL2 (recorded honestly). No orphan
  autonomy/proxy processes remained after batches (some shutdowns required
  launcher SIGINT→SIGTERM escalation under load; returncode -15 on 5 attempts;
  no remaining processes).

### 18.3 Protocol/evaluator findings and fixes

- **Autonomous vs independent discrepancy:** seed 1002 was recorded as
  independent task success even though autonomous execution returned
  `PERCEPTION_NEEDED` with 0 steps; the red cube was already left of the green
  cylinder at initial snapshot and remained unmoved. This is reported as a
  discrepancy and a frozen relative-placement criterion limitation, not as a
  manipulation success.
- **Frozen manifest/scenario mismatches (unchanged, documented):** seed 1005
  instruction/protected selector references a green cylinder absent from
  `basic_pick_place` (only blue cylinder); seed 1009 instruction
  `Place the blue block next to the yellow cube` on `object_library_showcase`
  was rejected (`UNSUPPORTED_ATTRIBUTE 'next'`) and its frozen criteria
  reference a missing green cylinder/red cube; seed 1006 criteria lacks
  manipulation family/selectors for independent physical goal evaluation; seed
  1011 fault proxy was ready but never triggered due pre-instruction host
  stalls (live fault-injection path not exercised in Smoke).
- **Evaluator/runner reporting defects fixed with regression tests (no
  thresholds/prompts/planner/safety/success-definition/seed changes):**
  aggregation fault-injection episode count previously treated initialized
  empty `[]` as injection metadata (reported 12 instead of actual 0); host-pause
  failed episode count now uses primary structured `HOST_SCHEDULING_STALL`
  (reported 4 legacy token matches → 10 primary structured) with legacy
  fallback; end-to-end metrics now include explicit `error` ratio; runner
  `instruction_submitted` metadata now distinguishes CLI pre-submission
  readiness failures via `cli_invoked`/result checks (preserved Smoke
  attempt records predate this fix and are interpreted using CLI result
  error/empty trace evidence). Earlier summary preserved as
  `summary_pre_evaluator_fix.json`; corrected summary uses the preserved
  executed manifest/attempts. No new Smoke episodes were run under the
  refrozen manifests.
- **NOT RUN:** consolidated 80-episode physical manipulation cohort, deferred
  nominal 20, deferred repeated fault 33, Standard 50 held-out, Extended 100
  held-out, all ablation configurations, and explicit held-out evaluation on
  seeds 9001–9100 remain **NOT RUN**; held-out seeds remain untouched.

## 19. Runtime reliability audit, protocol remediation and corrected Smoke v2 qualification status

**Status: corrected Smoke v2 protocol/manifests are finalized and statically
validated; live execution is BLOCKED/PARTIAL after three consecutive scheduled
episodes failed with primary `HOST_SCHEDULING_STALL` or host-pause safety
latches, the subsequent bounded host-conditioned stabilization gate failed
(sections 19.3–19.4), and after process-isolated headless rendering was
implemented/verified offline and in ROS tests, a host-resource preflight again
blocked a full-stack retry (section 19.5); all other benchmark suites remain
NOT RUN.** The protocol-validated corrected manifest is
`full_system_instruction_smoke_v2` (manifest version 2, schema version 2). Its
preserved executed hash is
`0929837f808daab18652cf7fcb99deb18f3afa043bfed85765cba173b93d907d`, bound to
software hash
`3493d143154bd01d2268d40348f687f073f6ec1b51eb74f7864b9b0be213f95b` and
config hash
`b8fc208bfc556aa8ca53a9eab0915e29b3c18a4fdd9499e44f99ba1b6c9f01a6`. After
runtime diagnostics identified objective sampler/placement/thread-limit
defects, the manifest set was explicitly refrozen to bind software hash
`f91742d5f40424df75977327dea6bb0a334401e632d2d82b726c577383960a89` and
config hash
`148b8e4b1945fac1598a0fe5e8895fe26f3dd365bf90c170f128f224dc53fa7c`
(Smoke v2 `39998020…`, zero semantic diff artifact
`benchmarks/manifests/archive/smoke_v2_diag_refreeze_field_diff.json`).
Process-isolated rendering changes were then refrozen once via the official
tool with zero semantic field differences, binding software hash
`8f3a304201b00ad3f135aef57a77d56e0e8c539f10eeb7245e918ca26aa7c640` and
config hash
`5c0ea901fd800723deef0e08969a5fd5c89f88228f52876d2be0a160cf5b78ab`;
current Smoke v2 hash is
`e4c7ebd68f18c0532a4c64d896c2297fed604b62e796025f030a3b4dc507e4c8` (exact
diff artifact `benchmarks/manifests/archive/smoke_v2_iso_refreeze_field_diff.json`).
All earlier manifests, the executed `0929837f…` manifest, preserved attempt
logs and the pre-final `5cd763e5…` archived attempt remain untouched in
`benchmarks/manifests/archive/` and `artifacts/benchmarks/runs/`. No episodes
were executed under either refrozen manifest: the stabilization gate failed
before process isolation, and the later post-isolation host preflight failed
without launching. The unchanged frozen runner/evaluator/manifest definitions
remain hash-bound; the signal-safe supervisor described below is outside the
stored manifest software map and does not alter manifest hash, launch
arguments, evaluator semantics or safety thresholds, and records its own script
path and SHA-256 in interruption metadata for traceability.

### 19.1 Runtime audit, committed mitigations and signal-safe supervisor

- The benchmark runner and prior unified qualification share the same
  `SystemLaunchProcess`/`system.launch.py` argument surface
  (`auxiliary_cpus=1-7`, `safety_core_placement=auto`, `auxiliary_nice=10`,
  camera 0.25 Hz 640×480, planner keep-alive 10m, timeouts 300/420/60/10,
  CPU-only). No safety threshold, stale-state timer, validation rule,
  collision margin, success definition, model/prompt/threshold or seed was
  changed; no stale discount, fake heartbeat, disabled monitoring or automatic
  e-stop clearing was added.
- `config/benchmark_runtime.yaml` is the committed runtime profile consumed
  explicitly by the runner and passed to `system.launch.py`: camera
  rate/resolution, timeouts, planner keep-alive, executive tick period,
  auxiliary nice value, and explicit thread environment caps
  (`OMP/OPENBLAS/MKL/NUMEXPR/VECLIB/OPENCV_FOR_THREADS_NUM=1`,
  `LP_NUM_THREADS=2`, `TOKENIZERS_PARALLELISM=false`). `scripts/env.sh`
  defaults `OPENCV_FOR_THREADS_NUM=1` and `TOKENIZERS_PARALLELISM=false`; the
  perception inference worker sets OpenCV threads to 1, caps tokenizer
  parallelism before importing Transformers/tokenizers and records it. The
  tokenizer cap was verified offline: batch tokenization of 64 prompts created
  8 rayon worker threads without the cap (1→9 threads) and created none with
  `TOKENIZERS_PARALLELISM=false` (1→1 threads).
- Runtime diagnostics remediated objective accounting/placement issues:
  (a) resource-sampler per-process CPU accounting now timestamps each
  `/proc/<pid>/stat` read after the read, preventing a host scheduling pause
  during sampling from inflating inferred CPU-core usage above the machine's
  logical CPU count (the preserved seed-1003 record's
  `peak_tree_cpu_cores=11.546` on 8 CPUs is explained as this accounting
  artifact; per-CPU busy fractions independently reached 1.0);
  (b) Ollama placement now matches both the `ollama serve` supervisor and its
  spawned `llama-server` runner process, so all 14 server threads and 18
  runner threads are pinned to CPUs 1–7 at nice 10 rather than only the
  supervisor; (c) the benchmark harness main thread, instruction CLI,
  evaluator ROS client and sampler stay off the reserved safety CPU when the
  ≥8-CPU placement topology is active, while the launch parent is deliberately
  started first with the full CPU mask so `sim_node`/`safety_monitor_node` can
  still select CPU0 themselves. Focused unit tests cover the sampler parser
  (spaces/parentheses in `comm`), post-read sampler timing bound,
  Ollama/llama-server matching, harness CPU mask/affinity and tokenizer thread
  environment defaults. No safety threshold, stale timer, canary, validation
  rule, collision margin, success definition, model/prompt/threshold or seed
  was changed.
- The runner propagates the thread environment to the unified launch, fault
  proxies and instruction CLI, passes `planner_num_thread=6` from committed
  `config/planning.yaml`, warms the local Ollama model with CPU-only
  `num_thread=6`/`num_gpu=0`/`num_ctx=4096`, re-applies Ollama affinity/nice
  after load, and records actual process-tree affinity/nice/thread counts,
  per-CPU utilization and `/clock`, `/joint_states`, `/tf` arrival-gap
  evidence. Runtime audit of live records confirms: `sim_node` and
  `safety_monitor_node` on CPU0 nice 0; motion/perception/scene/skill/planner/
  executive/readiness nodes on CPUs 1–7 nice 10; spawned helper processes on
  CPUs 1–7 (pre-final perception worker child on CPUs 6–7 nice 15, 5 threads;
  final-run resource tracker on CPUs 1–7 nice 10); Ollama server and loaded
  `llama-server` on CPUs 1–7 nice 10; only the lightweight `ros2 launch`
  parent is unpinned (3 threads). Thread environment and launch arguments match
  the committed profile; peak tree threads 170–175 and process count 12.
  No placement violation or demonstrated oversubscription bug was found. The
  seed-1003 record's `peak_tree_cpu_cores=11.546` exceeds the 8 logical CPU
  count and is treated as a sampler accounting anomaly rather than evidence of
  an unpinned heavy process (per-CPU busy fractions independently reached 1.0
  on all CPUs; external host scheduling stalls remained dominant).
- **Signal-safe supervised runner (`scripts/benchmark_runner_supervised.py`):**
  the frozen runner uses `rclpy.init()` default signal handling, so an outer
  SIGINT/SIGTERM delivered directly to the runner can shut down the rclpy
  context underneath final snapshots and produce an invalid-context traceback
  that obscures the infrastructure interruption (observed in the pre-final
  attempt). The supervisor runs the unchanged runner in a separate session,
  intercepts outer SIGINT/SIGTERM/SIGHUP, and cancels the active instruction
  CLI gracefully with SIGINT first (never signaling the runner process group
  while rclpy is active). It applies bounded SIGINT→SIGTERM→SIGKILL escalation
  for a stuck CLI, gracefully stops launch/proxy process groups only during
  startup/no-CLI phases or at the overall bound, cleans tracked children, and
  preserves partial attempt directories, logs, CLI results, trace/snapshot
  references, `supervisor_events.jsonl` and per-attempt
  `supervisor_interruption.json`/`attempt_interruption_partial.json`.
  Interrupted newly written records are classified as
  `infrastructure_interruption`/`interrupted` (raw pre-supervisor values
  preserved) and the summary is refreshed. Regression tests cover CLI
  SIGINT cancellation, SIGINT→SIGTERM escalation, startup launch-group stop,
  partial metadata/sidecar preservation, timestamp-based active-attempt scoping
  and argument forwarding. Interruption metadata now also records the wrapper's
  own script path and SHA-256 so evidence remains traceable even though the
  wrapper is outside the manifest software-hash map. The final seed-1003
  interruption completed with clean launch shutdown returncode 0 and no
  invalid-context traceback.

### 19.2 Protocol validation and evaluator/accounting remediation

- Static protocol validator `scripts/validation/benchmark_protocol_validation.py`
  checks scenario/seed generation, selector/object/protected-object/
  destination/region existence/uniqueness, instruction parser support and
  attribute/color/relation consistency, criteria/instruction family alignment,
  pre-satisfied initial goals, expected-status/classification consistency,
  required evaluation-mode metadata, fault-probe triggerability/invocation
  rules and documented cross-profile overlaps. It runs during corrected Smoke
  build/freeze/verify and runner manifest loading; the preserved executed v1
  manifest fails with 87 findings covering all documented defect classes, while
  corrected v2 passes with zero errors.
- Corrected per-seed changes: 1002 right-of goal not initially satisfied and
  evaluator relation support; 1003 supported move-red-cubes instruction; 1004
  red-on-green stack matching two-block criteria; 1005 existing blue-cylinder
  protected object; 1006 dedicated `obstacle_pick_place` scenario with
  blue container/fixed obstacle and container-pick-place selectors/checks; 1007
  dedicated `pushing_benchmark` scenario with initial cube outside the green
  marked region; 1008 supported pick/place in `cluttered_scene`; 1009 supported
  left-of-blue-cylinder goal not initially satisfied; 1011 explicit required
  fault-probe invocation rule; 1001/1010/1012 unchanged goals. Evaluation
  policy is explicitly declared (`eval_mode_for_independent_evaluation=true`,
  autonomous_eval_mode/autonomous_packages_eval_mode false, evaluator-only
  ground truth; public-scene evaluator does not implement all corrected
  families) rather than inferred.
- Evaluator/accounting changes: relative relations (`right_of`,
  `in_front_of`, `behind`, `near`) supported; pre-satisfied goals and missing
  required state change reported as `invalid_benchmark_case`; configured fault
  probes must be invoked/recorded for fault-handling success; independent
  outcome categories (`task_success`, `clarification_or_rejection`,
  `fault_handling_success`, `infrastructure_interruption`,
  `invalid_benchmark_case`, `task_failure`) enforced with separate
  first-attempt/retry category counts and conditional denominators excluding
  infrastructure/invalid cases. Generic runner exceptions with host-stall
  evidence or infrastructure secondary categories are classified as
  infrastructure interruption (never task success/failure). Other frozen
  profiles were not executed or content-modified; only hash rebinding occurred
  on refreeze.

### 19.3 Live corrected Smoke v2 execution under preserved executed manifest `0929837f…`

**Pre-execution reconciliation:** the earlier statement "0 final-manifest
attempts, 11/12 not_run" mixed two run roots: the single pre-final corrected-
protocol attempt belonged to superseded manifest hash `5cd763e5…` (that run
root had 1 attempt and 11 not_run), while the then-final manifest `0929837f…`
run root was empty (12/12 episodes pending). After the bounded run below, the
`0929837f…` run root has 3 attempts and 9 not_run (statuses:
`error=2`, `cancelled=1`, `not_run=9`; complete=false; aggregation_status
`PARTIAL`). The archived `5cd763e5…` attempt remains preserved separately.

| Seed | Family / scenario | Status / outcome category | Primary failure | Instruction submitted | Key evidence |
| ---: | --- | --- | --- | --- | --- |
| 1001 | single_object_pick_place / basic_pick_place | `error` / `infrastructure_interruption` | `HOST_SCHEDULING_STALL` (secondary `SAFETY_LATCHED`) | false | Readiness monitor `joint_state_stale` latch at ~6–8 s; scheduler max gap 2.0009 s (all CPUs 0.42–2.00 s); wall 47.31 s; launch shutdown rc 0; 0 skills/contacts |
| 1002 | spatially_conditioned_placement / spatial_placement | `error` / `infrastructure_interruption` | `HOST_SCHEDULING_STALL` (secondary `SAFETY_LATCHED`) | false | Readiness monitor `joint_state_stale` latch; scheduler max gap 0.8203 s (all CPUs 0.62–0.82 s); stream max gap 0.7789 s; wall 34.992 s; launch shutdown rc 0 |
| 1003 | multi_object_sorting / sorting | `cancelled` / `infrastructure_interruption` | `HOST_SCHEDULING_STALL` (secondary `SAFETY_LATCHED`) | true | Readiness nominal; initial observation attempt 1 failed `MISSING_OBSERVATION` after ~370 s of host stalls; monitor latched `ESTOP` on `clock_stall` + `joint_state_stale` (2.515 s wall); scheduler max gap 3.1063 s (CPUs 2.78–3.11 s); stream max gaps `/clock` 3.0679 s, `/joint_states` 3.0836 s, `/tf` 3.0719 s; CLI `CANCELLED`/`CANCEL_GRACE_EXPIRED` exit 7 at 617.087 s after supervised SIGINT; wall 660.367 s; final safety `ESTOP`; launch shutdown rc 0; 0 skills, 0 plan attempts, 0 contact faults, 0 recovery, 0 steps; snapshot available |

- **Preflight windows:** all recorded under
  `artifacts/benchmarks/preflight_sessions/smoke_v2/`: seed 1001 launch window
  canary 0.0431 s, load1 0.483, available RAM 7393.53 MiB; seed 1002 canary
  0.0375 s, load1 1.016, RAM 7468.59 MiB; seed 1003 canary 0.0407 s, load1
  2.891, RAM 7462.45 MiB; all had zero Ollama resident models before launch and
  passed. The earlier post-fix preflight at 08:45:06Z blocked at 1.2067 s and
  launched nothing; the earlier clean pre-attempt window at 08:30 had canary
  0.0262 s and preceded the archived pre-final attempt.
- **Aggregation (final manifest run root):** scheduled 12; attempt records 3;
  evaluated records 3; not_run 9; infrastructure_interruption 3/12 (25%);
  task_success 0/12; task_failure 0/12; clarification_or_rejection 0/12;
  fault_handling_success 0/12; invalid_benchmark_case 0; first-attempt category
  counts identical to final (3 infrastructure, 9 not_run); retry attempts 0,
  retry outcome categories empty; `host_pause_failed_episodes=3`;
  `autonomy_evaluated_episodes=0` after excluding infrastructure cases.
  Completed skills 0; contact faults 0; operator resets 0 (no e-stop
  auto-cleared; the supervisor stop is an explicit maintenance interruption,
  not a reset); fault injection metadata episodes 0. Seed-1003 resources:
  peak load1 9.837; peak system CPU busy fraction 0.997; peak tree RSS
  4197.48 MiB; minimum available RAM 3283.47 MiB; 12 processes/170 threads;
  CPU thermal telemetry unavailable in WSL2. Seed-1003 behavior-tree snapshot
  preserved (task id `task-20261224T094346Z-5f316e25`, cancelled in OBSERVING,
  0 steps); trace path absent because no skill execution began; independent
  evaluation JSON saved under the attempt run directory.
- **Stop decision:** seeds 1001, 1002, 1003 are three consecutive scheduled
  episodes failing with primary `HOST_SCHEDULING_STALL` or host-pause monitor
  latches; execution stopped per the bounded stop rule and no further episodes
  or retries were launched. The seed-1003 SIGTERM to the supervisor was an
  explicit maintenance/operator stop after the host-pause latch and
  unproductive initial-observation stalls; supervisor metadata records
  `bounded maintenance timeout`, with an `operator_stop_note.json` sidecar
  documenting the host-pause/latch reason.
- **Exact remaining work under final manifest:** 9 first attempts not_run:
  seeds `1004` (size_based_stacking), `1005` (constraint_aware_manipulation),
  `1006` (obstacle_aware_manipulation), `1007` (pushing), `1008`
  (cluttered_environments), `1009` (unseen_object_arrangements), `1010`
  (ambiguous_or_impossible_instructions), `1011`
  (failure_injection_and_recovery), `1012` (single_object_pick_place).
  Seeds 1001/1002 (status `error`, attempt_count 1) are eligible for at most
  one manifest-policy retry (retry_on includes `error`) in a later quiet-host
  window; seed 1003 status `cancelled` is not listed in `retry_on`. All 12
  scheduled first attempts are required for a complete Smoke v2 result; the
  current profile is **BLOCKED/PARTIAL**, not a manipulation reliability
  estimate.
- **Preserved pre-final corrected-protocol attempt:** under archived manifest
  hash `5cd763e5…` (`artifacts/benchmarks/runs/5cd763e5…/`), preflight canary
  0.0262 s, readiness nominal, instruction submitted; external scheduling gaps
  escalated to scheduler max 4.2737 s, stream max gaps 4.129–4.1342 s, monitor
  `joint_state_stale` 4.145 s/`clock_stall` `ESTOP`; maintenance shell timeout
  sent SIGTERM, CLI `CANCELLED`/`CANCEL_GRACE_EXPIRED` at 562.203 s, runner hit
  invalid rcl context in final snapshots (pre-wrapper/pre-fix raw record
  preserved as `error`/`task_failure`, no independent evaluation; peak load1
  16.836, peak RSS 4436.84 MiB, min available RAM 2883.14 MiB). The supervisor
  and generic host-stall exception classification were added afterward; final
  manifest live attempts used the supervisor and produced clean shutdowns.
- **All larger suites and held-out seeds 9001–9100 remain NOT RUN and
  untouched.**

### 19.4 Host-conditioned runtime diagnostics and stabilization gate (FAILED / BLOCKED)

A bounded diagnostic and stabilization-gate campaign was run after the
corrected Smoke live attempts were blocked. No benchmark attempts were
consumed, no safety threshold/canary/stale timer was altered, and all launches
used development diagnostic scenarios only. Evidence is under
the gitignored `artifacts/benchmarks/diagnostics/` evidence directory and the
safety/monitor logs preserved alongside it.

- **Host-level measurements:** the Windows/WSL2 host (16 GB physical RAM, WSL2
  configured 10 GB/4 GB swap, 8 logical CPUs) was monitored from both sides.
  Even while the Linux guest was nearly idle, the Windows host reported only
  ~0.8–1.2 GB available physical RAM (90–96% physical load), 3–7 GB available
  commit memory out of ~52 GB, and 20–96% host CPU busy with background
  processes (editor, browser, OEM utilities and antivirus/paging activity).
  During the gate run host CPU averaged 78.12% and peaked at 100%, host
  physical load reached 96–99%, and available physical RAM fell from ~1.1 GB
  to a minimum of **18 MB** while the stack started; commit headroom fell to
  ~3.1 GB. Guest `/proc/pressure` CPU some-avg10 reached 64.5% during the
  baseline diagnostic run; guest memory pressure was low (no guest swap-in/out
  activity; guest MemAvailable stayed >3.5 GiB). WSL2 provides no CPU package
  thermal telemetry, so thermal state remains unverified.
- **Controlled CPU-load canary experiments (independent native processes per
  CPU, 20 ms timer, 50 ms event threshold):** idle max gap 0.0228–0.0511 s.
  Sweeps loading 2/4/5/6 guest CPUs gave max gaps 0.0304/0.0465/**1.706**/
  0.0415 s; loading 7 CPUs gave a 1.985 s gap on the unloaded CPU0
  (0.19–0.21 s on loaded CPUs) in one window and 0.047 s in an earlier
  window; loading all 8 CPUs produced simultaneous 0.41–2.53 s gaps across
  all eight CPUs. These results are non-monotonic across windows and track
  host CPU/memory pressure rather than guest worker count: pure CPU load can
  trigger episodic whole-VM multi-second pauses when the host is saturated,
  and reducing active guest CPUs alone did not reliably eliminate them.
- **Thread-limit effectiveness:** live process/thread audits confirmed the
  committed thread caps and affinity: `sim_node`/`safety_monitor_node` on CPU0
  (nice 0); motion/perception/scene/skill/planner/executive/readiness nodes on
  CPUs 1–7 (nice 10); the launch parent remains unpinned by design; the
  harness main thread and instruction CLI are pinned to CPUs 1–7 after launch.
  `llama-server` (6 compute threads, 18 total threads) and `ollama` (14
  threads) were pinned to CPUs 1–7 nice 10. `sim_node` created exactly two
  `llvmpipe-*` threads (`LP_NUM_THREADS=2`) on CPUs 1–7; all auto/ROS nodes
  inherited the single-thread OpenMP/BLAS/OpenCV and
  `TOKENIZERS_PARALLELISM=false` environment (13–24 mostly idle DDS/Python
  threads per node). Offline worker verification with the production resource
  helper gave PyTorch intra-op 2 threads, inter-op 1, OpenCV 1 thread,
  affinity CPUs 6–7 and nice +5, with 3 active threads after a tensor
  operation; tokenizer batch threading dropped from 8 created threads to 0
  with the tokenizer cap. Open3D/OMPL were not exercised live because the gate
  latched before perception started; their OpenMP/BLAS environment caps are
  inherited identically. No thread cap or affinity violation was found.
- **Diagnostic run 1 (development sorting seed 1003, prior to gate):** startup
  reached readiness in 15.47 s and a real inventory perception request ran
  for >200 s. Per-CPU busy measurements showed CPU0 at 100% peak (mean 0.905,
  84% of samples ≥0.90) shared by `sim_node` physics/state and the
  `safety_monitor_node`, CPUs 6–7 at ~100% peak (0.78–0.80 mean, driven by
  the two-thread perception worker pinned to CPUs 6–7 plus rendering/aux
  work), and CPUs 1–5 at 0.51–0.60 mean. During perception, the safety monitor
  recorded repeated scheduling gaps of 0.45–3.06 s and `sim_node` recorded
  matching 0.95–3.06 s slow publish/control phases, culminating in a monitor
  `ESTOP` on `joint_state_stale` (2.975 s wall) plus `clock_stall` and a
  cancelled CLI (exit 7) with zero skills executed. These stalls occurred in
  the real perception-inference phase with all safety caps active.
- **Bounded stabilization gate (development `basic_pick_place` seed 1001,
  after the fixes):** pre-warmup independent canaries showed no gap ≥0.05 s.
  Real local Ollama warm-up (`qwen2.5:1.5b-instruct`, 6 compute threads pinned
  to CPUs 1–7) took 50.02 s (vs ~23–29 s in earlier quiet windows) and
  produced independent all-CPU canary stalls of 1.64–2.96 s at the peak of
  model loading (max 2.9584 s) while host available RAM fell below 1 GB and
  host CPU reached 90%+. The unified stack then reached `SYSTEM_READY` at
  23.45 s, but the safety monitor observed `joint_state_stale` beginning at
  11:27:48.756 UTC, transitioned to `FAULT` at 48.941 UTC (joint-state wall
  age 1.170 s), and the simulator latched `ESTOP` at 50.706 UTC; the CLI
  returned `SAFETY_NOT_NOMINAL` (exit 5) without submitting the instruction or
  starting perception. Independent real stream gaps during the startup stall
  were `/clock` 3.0531 s, `/joint_states` 3.1151 s and `/tf` 3.1637 s, while
  independent per-CPU canaries over the same interval showed only a 0.3444 s
  maximum stall (CPU0; 0.299–0.285 s on CPUs 1/3) and the monitor showed
  0.310 s / 0.752 s scheduler gaps — i.e., the simulator publishing thread was
  blocked internally rather than the whole VM being paused. `sim_node` logged
  a single 2.911 s `physics_control_step` slow phase at 50.753 UTC. Shutdown
  took 7.14 s, launch exited rc 0 under host 99–100% CPU/paging pressure, and
  no stack processes remained.
- **In-guest GIL contributor identified:** an offline probe of the headless
  `CameraRenderer` used by `sim_node` showed that constructing the MuJoCo
  EGL/llvmpipe renderer in the render-worker thread can hold the Python GIL
  for **0.56–1.26 s** (heartbeat-thread stalls 0.5584 s and 1.2556 s;
  construction wall 0.70–1.58 s), while subsequent frame renders (0.42–0.74 s)
  released the GIL for the most part (heartbeat gaps <50 ms; a second
  construction still stalled ~0.24 s). Because the render worker is a thread
  inside `sim_node`, its first-render context creation can block the physics
  and state-publishing threads in the same process; under host stalls this
  extended to the 2.911 s physics step and 3.05–3.16 s ROS stream gaps that
  triggered the startup latch. A separate process-isolated renderer was
  subsequently implemented as the validated default and verified offline/ROS
  (section 19.5); safety thresholds must not be relaxed to mask it.
- **Gate result: FAILED/BLOCKED** (failures recorded: launch-window canary
  0.3444 s ≥ 0.25 s; stream gaps ≥0.5 s; safety latch; perception not
  started/completed; one slow-phase warning and two scheduling-gap warnings;
  full-run canary 2.9584 s ≥ 0.25 s during model warm-up). No further
  full-stack launches were attempted after the gate failure. Exact host
  conditions required before retrying any live gate or benchmark execution:
  sufficient physical RAM headroom for the WSL2 VM plus stack/models (observed
  host minimum available RAM of ~0.8–1.2 GB at idle and 18 MB during startup
  is insufficient; recommend a ≥32 GB host or closing host applications and
  background scans to leave ≥6–8 GB physical RAM free during WSL2 stack/model
  use), host CPU not saturated by other applications (loaded canary max
  <0.25 s over 10 s in the target window, host CPU comfortably below 50%),
  no heavy paging/commit pressure, and acceptable thermal conditions. The
  renderer GIL isolation prerequisite was subsequently addressed by the
  process-isolated renderer described in section 19.5; external host conditions
  remained insufficient at the later preflight. All other benchmark profiles,
  the deferred populations, Standard/Extended, ablations and held-out
  evaluation remain **NOT RUN** and held-out seeds 9001–9100 remain untouched.

### 19.5 Process-isolated headless rendering verification and host preflight (offline/ROS PASS; live gate BLOCKED)

Process-isolated headless rendering (`simulation.rendering.backend: process`)
was implemented as the validated default after the section 19.4 diagnosis. No
benchmark episode or full-stack stabilization launch was run under the final
manifest: the bounded host-resource preflight (Windows host telemetry + guest
resources + runner scheduler canary) failed its documented host conditions, so
the run was correctly stopped before launch and zero benchmark attempts were
consumed. Evidence is preserved under gitignored
`artifacts/benchmarks/diagnostics/` and
`artifacts/simulation/rendering_process/`.

- **Architecture:** the renderer is a `multiprocessing` `spawn` child that
  rebuilds its own `MjModel` from the compiled scene XML and owns a private
  mirror `MjData` and EGL/llvmpipe context; the parent sends only value-copied
  immutable snapshots (`qpos`, `qvel`, simulation/stamp time, reset generation,
  sequence, scenario name/hash, expected camera pose) over a pipe and receives
  frame bundles. It has no ROS, privileged, evaluator or actuator interfaces.
  The parent holds one latest pending snapshot, drops superseded/stale
  generation/scenario results, reloads the model in the same process on
  scenario reset when healthy, records startup/timeout/crash diagnostics with
  bounded cleanup, never auto-restarts in a loop, and replaces a failed worker
  only on explicit scenario reset. On hosts with ≥8 logical CPUs the child is
  pinned away from the reserved safety CPU and forces `LP_NUM_THREADS=2` and
  single-thread OpenMP/BLAS/MKL/NumExpr/vecLib/OpenCV caps before imports; the
  parent manager thread uses the same render CPUs.
- **Offline equivalence and GIL isolation:** child startup was 0.601 s, parent
  wait 1.132 s, 320×240 RGB-D frame latency 377.0 ms (RGB 332.0 ms + depth
  43.7 ms) versus 378.1 ms direct, with bit-exact RGB and depth arrays and
  identical camera pose, calibration, scenario identity, timestamps, sequence,
  submitted monotonic stamp and depth statistics. Parent heartbeat maximum gap
  was 0.0 s during renderer startup/frame work versus 14.5 ms for an independent
  control process on the same CPU (previous in-thread GIL probe measured
  0.558–1.256 s stalls during construction). Child RSS was 474.4 MiB, parent
  403.2 MiB; child thread audit showed 6 threads (including two `llvmpipe`
  threads) all on CPUs 1–7 with `LP_NUM_THREADS=2`, `MUJOCO_GL=egl`,
  `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` and
  `OPENCV_FOR_THREADS_NUM=1`. Latest-only queueing dropped superseded frames,
  generation/scenario changes discarded stale pending/in-flight results,
  model reload reused the same child PID and matched direct rendering exactly,
  startup error/timeout and `SIGKILL` crash were bounded with no orphan
  process, and post-submit caller mutation of the snapshot did not affect the
  queued immutable copy. A `sim_node`-only ROS continuity probe (development
  `basic_pick_place` seed 1001, `eval_mode=false`, 320×240 at 2 Hz) recorded
  809 `/clock`, 808 `/joint_states` and 808 `/tf` messages with maximum gaps
  32.1/32.0/32.4 ms, 14 published frames at 2.068 Hz, 2 superseded frames, zero
  failures, no slow-phase warnings and no traceback; diagnostics reported
  process backend/PID/ready, affinity `1..7`, startup 0.67 s and zero reloads.
  The ROS crash test killed the renderer child and verified `sim_node` stayed
  alive, clock/joint state kept advancing, e-stop/reset services responded
  under 0.5 s, no automatic restart occurred, and an explicit scenario reset
  spawned a new renderer PID with fresh frames and zero failures.
- **Host preflight (BLOCKED, no full-stack launch):** at 2026-12-24T12:54:50Z,
  15 one-second Windows host samples showed available physical RAM 1186.5–1309.8
  MiB (mean 1260.7) of 15676.8 MiB, physical memory load 91–92%, available
  commit memory minimum 4273.4 MiB of 52488.8 MiB, and host CPU busy mean
  34.23% / max 49.3%; top host consumers included memory compression, WSL2
  vmmem, editor/browser and OEM utilities. Guest probes showed MemAvailable
  7644.52 MiB, SwapFree 3572.9 MiB, load average 0.71/0.93/0.73, CPU pressure
  some-avg10 0.03%, and no thermal telemetry (`/sys/class/thermal` empty).
  The runner preflight itself returned `ok=true` with guest MemAvailable
  7615 MiB and scheduler canary max gap 43.7 ms, but the documented host
  requirement of ≥6–8 GiB free *host physical* RAM, no heavy host memory/commit
  pressure/paging, and verified thermal headroom was not met (and CPU thermal
  telemetry is unavailable in WSL2). The host-preflight decision preserved in
  the gitignored diagnostics evidence (including blocking reasons and
  guest/runner measurements) was: do not launch the full stack or stabilization
  gate; preserve blocked evidence; Smoke attempts remain 0 consumed under the
  final manifest.
- **Final v0.1.0 verification (2026-12-25):** Ruff check/format clean (295
  files); **521 unit passed** (75 deselected, 11 warnings, 45.75 s, including
  documentation-link/media/manifest-history hygiene tests); **50 architecture
  passed** (12.32 s); **16 sim non-render passed** (52.00 s); **12 render
  passed** (48.59 s, including the 3 offline process tests and ROS
  crash-isolation test); **45 integration non-render/non-model passed**
  (222.23 s); **2 real pretrained-model tests passed** (153.28 s, real pinned
  pipeline and ROS action with local snapshots); `colcon build --symlink-install`
  10 packages (75 s); `colcon test-result --verbose` 22 tests, 0 errors/
  failures/skipped (47.2 s); manifest `verify` PASS (live hashes, protocol
  validation, overlap audit); documentation link/media checks and
  `git diff --check` clean. No host-contention flakes occurred in this final
  clean run. All larger benchmark suites remain **NOT RUN**.
