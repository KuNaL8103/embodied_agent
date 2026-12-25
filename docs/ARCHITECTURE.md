# Architecture — embodied_agent

This document defines the architecture baseline, its non-negotiable constraints,
the implemented simulation/ROS 2 integration, the implemented event-driven
open-vocabulary perception subsystem, the implemented RGB-D 3D scene-
understanding and spatial-reasoning subsystem, the implemented kinematics/
collision-aware motion-planning and safety-supervision subsystem, the
implemented autonomous geometric manipulation-skill subsystem, and the
implemented local LLM symbolic-planning and deterministic-validation subsystem,
the implemented reactive behavior-tree executive and bounded recovery
subsystem, and the implemented unified full-system bringup, instruction CLI,
versioned benchmark manifests, resumable bounded benchmark runner and
independent system-level evaluator (`embodied_eval.benchmark_manifest` and
`embodied_eval.system_metrics`). Headless MuJoCo EGL rendering runs in a
dedicated spawned renderer process isolated from `sim_node` physics/state
publication and owns its own model mirror and EGL context. Full-system Smoke 12
benchmark execution was attempted and aggregated (host-stall-dominated; see
[BENCHMARKS.md](BENCHMARKS.md)); all larger benchmark suites and held-out
evaluation remain **NOT RUN**.

## 1. System context

Training-free language-guided robotic manipulation using local/pretrained
foundation models, MuJoCo simulation, ROS 2 Jazzy, and a Franka Panda arm:

```mermaid
flowchart TB
    U[Natural-language instruction] --> P[Local LLM symbolic planner\ncompact model via local Ollama]
    P --> V[Deterministic schema + semantic validator]
    V --> BT[Behavior-tree executive]
    BT --> SK[Reusable manipulation skills]
    BT --> PER[Event-driven perception\nGrounding DINO + SAM 2.1]
    PER --> SC[RGB-D scene understanding + tracking\nscene_node implemented]
    SC --> BT
    SC --> PL[Motion planning\nMink IK + isolated scene + OMPL + TOPPRA]
    PL --> EXEC[Trajectory executor + independent safety monitor]
    EXEC --> SIM[sim_node: MuJoCo Franka Panda tabletop simulation\nROS 2 Jazzy]
    SIM --> BT
    SIM -. privileged only in eval_mode .-> EVAL[Independent evaluator]
```

Target operating system: Ubuntu 24.04 LTS, Python 3.12, ROS 2 Jazzy.
Primary validated profile: **CPU-only**. GPU acceleration is optional and must
be explicitly enabled by a resource profile.

## 2. End-to-end pipeline (perception, scene, planning, executive, skills, motion, unified bringup and benchmark infrastructure implemented)

The autonomy pipeline is shown below; the behavior-tree executive, unified
bringup, instruction CLI, versioned manifests, resumable benchmark runner and
independent evaluator are implemented. Perception (pinned Grounding DINO Tiny +
SAM 2.1 Hiera Tiny in an isolated worker process), RGB-D scene understanding
(metric reconstruction, localization/geometry, tracking, spatial relations,
validated scene graph, depth-derived unknown obstacles, and collision-payload
conversion), local symbolic planning (deterministic grounding, schema-
constrained compact local LLM generation, deterministic symbolic validation
and bounded repair), geometric manipulation skills (grasp synthesis and
parameterized reach/grasp/pick/place/push/stack/release/retreat/home/
perception-pose skills), and the motion-planning/runtime portion (Mink IK,
isolated planning scene, OMPL, TOPPRA, trajectory validation/execution, and
safety monitor) are implemented and available as ROS-independent libraries and
ROS nodes/actions:

```text
Natural-language instruction
  -> object-query extraction
  -> event-driven RGB-D observation
  -> Grounding DINO Tiny detection
  -> SAM 2.1 Hiera Tiny segmentation
  -> Open3D metric reconstruction
  -> localization and tracking
  -> structured spatial scene graph
  -> local LLM symbolic planning (/planner/plan_task)
  -> deterministic grounding and validation
  -> reactive behavior-tree executive (/executive/execute_instruction)
       -> preconditions, freshness, independent step revalidation
       -> bounded recovery selector (retry, targeted re-perception,
          alternative grasp, motion replan, symbolic REPAIR, safe termination)
       -> postcondition checks from fresh observations
  -> /skills/execute geometric manipulation skill
  -> geometric grasp synthesis
  -> Mink IK
  -> OMPL collision-aware planning
  -> TOPPRA trajectory timing
  -> feedback trajectory execution (sim_node action servers)
  -> final goal verification from fresh perception-derived scene graph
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
    SIM -->|/camera/color/*, /camera/depth/*| PER[perception_node\nimplemented]
    PER -->|/perception/detect action| SCENE[scene_node\nimplemented]
    SCENE -->|/scene/graph, /scene/markers, /scene/get_graph| CLIENT
    SCENE -->|UpdateScene collision_scene_json| CLIENT
    SIM -->|/diagnostics, /joint_states, /tf| SCENE
    SIM -->|/diagnostics| MON[safety_monitor_node\nimplemented]
    SIM -->|/safety/status| ALL
    CLIENT[TrajectoryExecutor / motion_service clients] -->|FollowJointTrajectory, reset, estop| SIM
    CLI[ROS action/service clients] -->|GripperCommand, reset, estop| SIM
    MOTION[motion_service_node\nimplemented] -->|isolated planning library| PLANNER[Mink IK / isolated scene / OMPL / TOPPRA]
    CLIENT -->|/motion/solve_ik, plan_joint_path, update_planning_scene| MOTION
    SKILL[skill_server_node\nimplemented] -->|/scene/update, /scene/get_graph| SCENE
    SKILL -->|/motion/* services, FollowJointTrajectory, GripperCommand| MOTION
    SKILL -->|/joint_states, /safety/status| ALL
    SKILL -->|/skills/execute| CLIENT
    PLAN[task_planner_node\nimplemented] -->|local Ollama localhost| OLLAMA[Ollama server]
    PLAN -->|/scene/graph subscription, /scene/get_graph| SCENE
    CLIENT -->|/planner/plan_task| PLAN
    EXECNODE[executive_node\nimplemented] -->|/planner/plan_task| PLAN
    EXECNODE -->|/scene/update, /scene/get_graph, /scene/graph| SCENE
    EXECNODE -->|/skills/execute, /skills/get_state| SKILL
    EXECNODE -->|/safety/status, /safety/monitor_status, /diagnostics| ALL
    EXECNODE -->|/executive/status, /bt/snapshot| CLIENT
    CLIENT -->|/executive/execute_instruction| EXECNODE
    MON -->|/safety/trigger_estop| SIM
    MON -.->|/safety/monitor_status, diagnostics| ALL
    EVAL[evaluation tooling\neval_mode only] -.->|/sim_eval/get_ground_truth, /sim_eval/inject_fault| SIM
```

Node implementation status:

| Node | Current status |
| --- | --- |
| `sim_node` | **Implemented and verified** (`embodied_sim`) |
| `env_probe` (diagnostic) | **Implemented and verified** (`embodied_bringup`); environment diagnostic only |
| `safety_monitor_node` | **Implemented and verified** (`embodied_motion`); separate process observing legitimate ROS interfaces |
| `motion_service_node` | **Implemented and verified** (`embodied_motion`); thin ROS wrapper over ROS-independent motion library |
| `perception_node` | **Implemented and verified** (`embodied_perception`); event-driven action, isolated inference worker process |
| `scene_node` | **Implemented and verified** (`embodied_scene`); event-driven `/scene/update`, graph markers/query, freshness/reset checks, collision payload |
| `skill_server_node` | **Implemented and verified** (`embodied_skills`); thin `/skills/execute` action over ROS-independent skill cores |
| `task_planner_node` | **Implemented and verified** (`embodied_task_planning`); thin `PlanTask` action over ROS-independent deterministic grounding/validation/bounded-repair core and local Ollama loopback client |
| `executive_node` | **Implemented** (`embodied_executive`); thin `ExecuteInstruction` action, `/bt/snapshot` service, `/executive/status` topic over ROS-independent py_trees executive core |
| `eval_node` | Standalone ROS evaluation node not implemented; the evaluator, manifests, resumable runner and bounded CLI tooling are implemented in `embodied_eval` and `scripts/validation/` |

### `embodied_perception` subsystem

`embodied_perception` is a ROS-independent perception pipeline with a thin ROS
2 action node and a dedicated inference worker process. It never imports
`embodied_sim.privileged` or `embodied_eval`, never references `/sim_eval` or
ground-truth state, and never writes actuators.

| Module | Responsibility |
| --- | --- |
| `configuration.py` | Loads/validates `config/perception.yaml`, profiles, canonical categories/synonyms/color terms, model pins, query/worker/observation/resource settings, canonical config hash |
| `model_registry.py` / `resource_manager.py` | Verified local-only model snapshot manifest/path checks, CPU/CUDA resource-profile resolution, lazy load/release accounting, resident-model diagnostics, memory measurement |
| `detector.py` / `segmenter.py` | Transformers Grounding DINO Tiny box/text inference and SAM 2.1 Hiera Tiny box-prompted mask inference; model-type warning capture; bounded batches; deterministic preprocessing/postprocessing hooks |
| `query_processor.py` | Query normalization/canonicalization, color-term extraction, deduplication, token/length limits, curated inventory prompt groups and batches |
| `postprocessing.py` | Category thresholds/aspect/area filters, synonym-aware box/mask suppression, nested container preservation, targeted color filtering, ambiguity metadata, border/quality flags |
| `mask_codec.py` / `image_utils.py` / `ros_conversions.py` | Row-major background-first RLE mask encode/decode/validation, direct Image↔NumPy parsing, CameraInfo/diagnostic conversions, result serialization |
| `color_classifier.py` / `region_detector.py` | Deterministic mask-restricted color classification and explicitly labeled classical HSV marked-region backend |
| `perception_pipeline.py` | End-to-end pipeline orchestration, stage timings, failure handling, schema-validated result payload |
| `inference_worker.py` | Spawned worker process protocol, bounded startup/cancel/timeout/shutdown lifecycle, crash/startup failure mapping, late-result suppression, worker restart |
| `observation_buffer.py` | Bounded synchronized RGB-D/CameraInfo/clock/diagnostics bundle assembly, exact observation IDs, generation tracking, stale/freshness checks, latest-eligible selection |
| `debug_visualization.py` | On-demand overlay rendering from genuine source RGB + detections/masks/colors/ambiguity |
| `perception_node.py` | ROS 2 action server `/perception/detect`, `/perception/debug_image`, goal validation, observation selection/freshness/reset checks, single-active-request policy, cancellation/timeout handling, diagnostics metadata |

**Inference isolation (D11):** model loading and inference occur only in the
worker child process; the node remains responsive to cancellation, e-stop,
clock/joint/observation callbacks, and concurrent motion/safety processes.
Only one request runs at a time; concurrent goals receive `PERCEPTION_BUSY`.
Worker cancellation uses cooperative acknowledgement followed by a bounded
terminate/restart grace; timeouts terminate an unresponsive worker and discard
late results. Physics/safety never wait on perception.

**Observation and evaluator boundary (D3, D7, D10):** perception consumes only
camera-derived RGB-D/CameraInfo observations and timestamps/reset generations.
In explicit `eval_mode=true` only, `sim_node` caches bounded exact camera-frame
qpos snapshots and the privileged `GroundTruthProvider` renders instance
segmentation/visibility masks for the evaluator from the matching snapshot;
legacy ground-truth calls retain their original pose-list behavior. Perception
metrics are computed in `embodied_eval` from predictions and independent
evaluator masks, never inside autonomous perception. Best-effort camera topics
can occasionally require an evaluator-side capture retry before the node
commits a synchronized bundle; the node deterministically rejects missing or
stale observations rather than substituting another frame.

### `embodied_scene` subsystem

`embodied_scene` is a ROS-independent calibrated RGB-D scene-understanding
library with a thin ROS 2 node. It consumes only camera-derived RGB-D
observations, `CameraInfo`, timestamp-correct TF transforms, legitimate robot
joint state, and open-vocabulary perception results from `/perception/detect`.
It never imports `embodied_sim.privileged` or `embodied_eval`, never references
`/sim_eval` or ground-truth state, and never writes actuators or live simulator
state.

| Module | Responsibility |
| --- | --- |
| `configuration.py` | Loads/validates `config/scene.yaml`: output/robot-base frames and D9 spatial convention, freshness/planning-age limits, RGB-D/point-cloud/table/geometry settings, semantic consistency, obstacle discovery/robot exclusion, tracking, relation thresholds, collision padding, node parameters, and canonical config hash |
| `geometry.py` | Direct NumPy calibrated back-projection (`X=(u-cx)z/fx`, optical frame), mask-eroded instance point extraction, depth-discontinuity/flying-pixel rejection, radial outlier filtering, bounded voxel downsampling, 3D connected-component clustering, minimum-area rectangle, circle/sphere fitting, yaw canonicalization/symmetry helpers, oriented 3D box geometry, and bounded deterministic farthest-point instance samples |
| `support.py` | Deterministic depth-derived RANSAC table/support plane estimation in a bounded ROI, static table prior used only as a consistency check/bounded ROI (no silent fallback unless configured), normal/height/residual/confidence validation and structured failure statuses |
| `objects.py` | Single-view geometry estimation (box, cylinder, sphere, elongated/capsule, irregular/container/tray/cup, unknown obstacle), support-z alignment, hollow container interior bottom/wall/rim estimation, quality/uncertainty bounds, partial-observation flags, and yaw observability/symmetry periods |
| `obstacles.py` | Depth-residual unknown obstacle discovery after semantic-mask removal and robot exclusion built from timestamp-correct link TF poses; clustering, conservative OBB fitting, explicit occlusion/uncertainty padding, and unlabeled depth-derived node metadata |
| `tracking.py` | Hungarian association using 3D distance, uncertainty gates, label/color/dimension compatibility, and footprint overlap; persistent monotonic scene IDs; `TENTATIVE`/`CONFIRMED`/`OCCLUDED`/`LOST`/`STALE` lifecycle; duplicate merging; reset-generation invalidation without ID reuse; damped visibility shifts vs confirmed motion; uncertainty growth; out-of-order rejection; validated manipulation relocation hints that reserve semantic identities and strict separation of semantic/visual-region/unknown-depth roles |
| `relations.py` | Deterministic D9 robot-base spatial reasoning: `left_of`/`right_of`, `in_front_of`/`behind`, `near`, `inside`, `on_top_of`, `supported_by`, `larger_than`/`smaller_than`, and `obstructing` with separation/deadband thresholds, evidence JSON, status (`ASSERTED`/`UNCERTAIN`/`UNKNOWN`), and confidence; midpoint-sampled footprint overlap and geometric top-contact attribution support near-equal stack footprints and carried-over supports; unknown obstacles participate in obstruction checks |
| `graph.py` | Pydantic schema-validated `SceneGraphModel` and compact planner/LLM view: finite poses/dimensions, unique object IDs, validated relation endpoints, node kinds (`semantic_object`, `unknown_obstacle`, `visual_region`), point-cloud sample and manipulation-ineligibility fields, metadata/freshness/planning-usability, known limitations and abstentions |
| `pipeline.py` | Orchestrates mask decode, point clouds, table/object geometry, cross-label semantic consistency and nested container preservation, support resolution, deterministic manipulation-eligibility assessment, unknown obstacle discovery, hint-aware tracking updates, spatial relations, validation, serialization, stage timings, and explicit `source_mode` labeling |
| `collision.py` | Converts planning-usable scene graphs into motion `CollisionObject` payloads with uncertainty/occlusion padding; decomposes hollow containers into bottom + four walls and cups into bottom cylinder + wall boxes; uses conservative OBBs for unknown obstacles; rejects stale/reset/version-mismatched graphs and offline replay payloads by default |
| `ros_conversions.py` / `ros_transforms.py` | Typed ROS graph/relation messages, JSON conversion, visualization markers, direct Image/CameraInfo parsing, thread-safe timestamp-indexed TF store with long-history retention, and transform/rotation drift checks without object TF frames |
| `scene_node.py` | ROS 2 `/scene/update` action (inventory or targeted queries with validated relocation hints), `/scene/graph`, `/scene/get_graph`, `/scene/markers`, `/scene/diagnostics`; synchronized camera buffer with stale-bundle capture rejection, exact observation-id perception request, observation-time joint/TF context, single active update, cancellation/timeout, post-inference freshness/stability assessment, reset invalidation, marker rendering, and runtime no-privileged-interface behavior |

**Scene freshness and planning usability:** a graph is `CURRENT` when captured
within the short observation window. Because CPU-only perception inference takes
tens of seconds, a captured graph remains usable as `STABLE_AGED` (up to the
configured planning-age limit) only when the reset generation is unchanged,
robot joint drift remains below `max_robot_joint_drift_rad`, and camera
translation/rotation drift remains below configured limits; otherwise the node
returns `ROBOT_MOVED_DURING_INFERENCE`, `CAMERA_MOVED`, `STALE_OBSERVATION`,
`RESET_INVALIDATED`, or `TF_UNAVAILABLE`. `STABLE_AGED` is explicitly labeled as
single-view evidence that cannot exclude unattended object motion.

**Unknown obstacles and collision conversion:** visible depth occupancy not
explained by semantic instance masks or the robot becomes `unknown_obstacle`
nodes without invented labels. Their collision geometry is a conservative OBB
with explicit occlusion/uncertainty padding. Offline artifact-replay graphs are
labeled `source_mode="offline_artifact_replay"`; the motion service rejects
that source mode as authoritative live planning input, and offline planning
studies must opt in explicitly when constructing an isolated planning scene.

### `embodied_skills` subsystem

`embodied_skills` is a ROS-independent geometric manipulation library behind a
thin `/skills/execute` action node. It consumes observed scene graphs through
`/scene/get_graph` and `/scene/update`, legitimate robot state and safety
status, and the public motion/gripper interfaces. It never imports
`embodied_sim.privileged` or `embodied_eval`, never references ground-truth
state, and never creates live-scene attachments or writes actuators directly;
carried-object attachment exists only in the isolated planning scene and in
holding-state bookkeeping.

| Module | Responsibility |
| --- | --- |
| `configuration.py` | Loads/validates `config/skills.yaml` (`manipulation_skills`): frame conventions, home/perception poses, timeouts, gripper/grasp/pick/place/push/reach/retreat/scene/holding/motion/trace parameters, catalog validation, canonical config hash |
| `types.py` | Typed outcome codes (`SUCCESS`, `NO_GRASP_FEASIBLE`, `GRASP_NO_CONTACT`, `GRASP_SLIP`, `MOTION_PLAN_FAILED`, `UNREACHABLE`, `COLLISION_EVENT`, `OBJECT_NOT_FOUND`, `OBJECT_MOVED`, `STALE_SCENE`, `PLACE_UNSTABLE`, `TIMEOUT`, `CANCELLED`, `ESTOPPED`, structured validation/verification codes), holding states, skill parameter/destination models, grasp candidates, placement plans |
| `registry.py` / `skill_base.py` | Catalog registration and metadata, deterministic catalog export, declared preconditions/effects/outcomes, common validation, stage timing, progress, cancellation, timeout, e-stop, tracing |
| `eligibility.py` | Deterministic manipulation-eligibility and referring-phrase helpers derived from observed geometry/color/uncertainty fields |
| `grasp.py` / `holding.py` | Deterministic top-down/side grasp synthesis with scoring/rejection and collision validation; holding-state machine with measured-width/proprioceptive/visual verification, slip marking, isolated carried attachment, reset and e-stop handling |
| `placement.py` | Typed placement/destination feasibility for containers, marked regions, support surfaces, stacks, and relative-object relations; footprint containment, clearance, symmetry yaw and bounded free-axis offsets |
| `motion_backend.py` | Thin adapter over the isolated planning scene, IK, Cartesian paths, OMPL/direct planning, TOPPRA timing, trajectory execution and gripper commands; collision-policy support for narrow intended contacts and carried objects |
| `scene_state.py` | Skill scene session: freshness/version/reset checks, freshness-bounded targeted/inventory refresh, relocation hints and identity-preserving merge, support-plane-aware spatial conversion, unexpected-motion rejection, carried-over uncertainty padding |
| `skills_motion.py` / `skills_grasp.py` / `skills_place.py` | Parameterized `reach`, `move_to_perception_pose`, `move_home`, `grasp`, `pick`, `place`, `stack`, `release`, `retreat`, and `push` behaviors with pre/post verification, stale-scene rejection, structured effects, safe failure outcomes, and bounded waiting for the measured post-release gripper width before confirming release |
| `skill_node.py` / `trace.py` | Thin ROS 2 `/skills/execute` action server with typed payload validation, single-active-skill concurrency, busy/cancel/timeout/e-stop handling, shared state subscriptions, JSONL trace writer; no privileged interfaces |

### `embodied_task_planning` subsystem

`embodied_task_planning` is a ROS-independent instruction-grounding,
schema-constrained local-LLM planning, deterministic validation, and bounded-
repair library behind a thin `/planner/plan_task` action node. It consumes
scene graphs and legitimate conversation/request state only; it never imports
`embodied_sim.privileged` or `embodied_eval`, never references `/sim_eval` or
`/eval/` interfaces, and never calls skills, motion, or actuator interfaces.
Its output is symbolic JSON over the generated skill catalog; the local LLM
never emits executable code, shell commands, actuator commands, joint
trajectories, or raw poses/waypoints.

| Module | Responsibility |
| --- | --- |
| `configuration.py` | Loads/validates `config/planning.yaml` (local loopback endpoint, selected model tag/digest, generation limits, prompt/catalog hashes, node action/scene topic/timeouts), canonical config hash, default project-root discovery |
| `catalog.py` | Loads and verifies the deterministic generated skill catalog (`config/skill_catalog.yaml`), exposes compact catalog summaries, validates strict planner-exposed parameter subsets, computes content hashes |
| `schemas.py` | Strict Pydantic v2 schemas with `extra="forbid"`: plan statuses, discriminated-union destinations (`container`, `marked_region`, `support_object`, `relative_object`; raw `table_pose` intentionally excluded from LLM schema), discriminated-union constraints, strict skill-specific step parameters, goal/task/validation/generation/trace models; JSON-schema postprocessing restricts per-request skills/destinations and requires exact fields |
| `resolver.py` / `instruction.py` | Deterministic instruction analysis, category/color/size/spatial reference parsing and resolution over scene graphs, quantifier and exception handling, obstruction/protected handling, stack/arrange ordering, goal and constraint derivation, deterministic ambiguity/missing/uncertain/infeasible/unsafe guards, compact grounded context and bounded scene LLM view |
| `symbolic_state.py` / `validator.py` | Independent symbolic state and plan simulator (empty-gripper/holding preconditions, pick/place/stack/push/release effects, container/marked-region/support/relative placement geometry and reach constraints, protected-object and goal/constraint checks, capacity/overlap checks); coarse feasibility guard and deterministic post-generation validation |
| `llm_client.py` | Local loopback Ollama client with model/digest verification, schema-constrained `/api/chat` structured output (`format`, `think=false`, deterministic options), bounded retries/timeouts, cancellable socket-abort request worker that discards late responses, model unload; rejects non-loopback endpoints |
| `prompts.py` | Versioned deterministic system/user prompts embedding catalog summary/rules and bounded scene/grounding context, untrusted-text sanitization, compact exact-grounded repair feedback, extraction prompts |
| `planner.py` | `PlanningService`: authoritative deterministic short-circuit guards, model-identity check, strict response parsing, symbolic validation, bounded repair (`max_repair_attempts <= 2`), trace/attempt/raw-output recording, structured failures, extraction mode |
| `planner_node.py` | Thin ROS 2 `PlanTask` action server with worker-thread inference, progress feedback, `/scene/graph` subscription + `GetSceneGraph` fetch, staleness/version/reset checks, single-active-request `BUSY`, cancellation/deadline handling, scene-change late-result rejection, non-executable output construction |

Planning request safety is layered: deterministic instruction/scene guards
resolve ambiguity, missing information, contradictory constraints, unsafe
instructions, holding preconditions, and coarse geometric infeasibility before
any LLM call; the LLM is asked only for grounded, coarsely feasible plans.
Generated output is constrained by a request-specific strict JSON schema
(allowed skills, catalog skill parameters, destination shapes, no raw poses or
code paths), then parsed with strict Pydantic schemas and validated by the
symbolic simulator and goal/constraint checker. Invalid plans never become
executable; failures preserve raw attempts and structured errors. Bounded
repair uses compact deterministically derived corrective requirements and is
limited to two repair attempts. Trace files and evaluation case records are
written atomically under gitignored artifact directories.

### `embodied_executive` subsystem

`embodied_executive` is a ROS-independent behavior-tree executive core with a
thin ROS 2 action/service wrapper. It coordinates the existing symbolic planner,
scene understanding, manipulation skills, motion/skill execution and
independent safety monitor; it never writes actuators, generates trajectories,
accesses privileged simulator state/evaluator modules, disables safety or
validation, or fabricates success.

| Module | Responsibility |
| --- | --- |
| `configuration.py` | Strict validated `config/executive.yaml`: interface names, instruction/resource limits, scene freshness/age limits, wall/simulation deadlines, step/retry/grasp/scene-refresh/motion-replan/symbolic-replan/global recovery budgets, recovery failure-to-action chains, safe-termination authorization gates, verification tolerances, `held_grasp_visual_verification` CPU-only proprioceptive pick option, ablation switches (`recovery_enabled`, `closed_loop_verification`, reserved `validator_enabled` that rejects false), tracing paths, node timings |
| `models.py` | Typed task statuses/stages, execution options validation (rejects safety/validation-disabling overrides), subject/constraint models, `BudgetTracker` that persists across tree rebuilds, isolated `ExecutionContext`, safety snapshot, scene/plan/skill operation outcomes, result/feedback/trace models, holding reconciliation |
| `adapters.py` | Non-blocking async operation protocol and fakes; planner/scene/skill/safety ports; ROS actions progress only through `poll()` on driver ticks |
| `revalidation.py` | Deterministic plan validation reusing the local symbolic-planning schemas/grounding/symbolic validator against the exact observed scene; per-step precondition revalidation (catalog/parameters, object existence/geometry/reachability, holding consistency, constraints, protected-object drift); remaining-plan JSON and structured REPAIR failure context; composite scene merge with explicit carried-over flags |
| `recovery.py` | Ordered configurable failure→recovery policy engine with applicability checks, per-step retry candidates, global action budgets, fatal safety classification, and bounded chain exhaustion → explicit termination |
| `goal_verification.py` | Independent final-goal/postcondition evaluator from fresh observed scene graphs and holding state: inside/region/support/relative/ordered-size predicates, `holding`/`gripper_empty`, `do_not_move` (never claims unobserved stationarity), container/region/support/relative placement constraints, carried-over/unavailable observations reported as uncertain; closed-loop-disabled ablation labeled `SKIPPED_UNVERIFIED` |
| `behavior.py` | `py_trees` step subtrees and recovery selector: CheckSafety → CheckPreconditions → EnsureFreshScene (Selector cached/retry) → ValidateStepAgainstCurrentState → Timeout(ExecuteSkill) → VerifyPostconditions → UpdateExecutionContext; bounded `RecoverySelectorBehavior`; root `Parallel` supervisor guard for safety/cancellation/deadline/reset; non-blocking updates, outstanding-action cancellation on terminate, late-result token invalidation, baseline postcondition reverification without repeating completed physical actions |
| `executor.py` | Non-blocking instruction state machine: validation/resource/safety gating, skill-server state query, scene acquisition/fetch, targeted/inventory observations, one validated `PLAN` request directly (deterministic clarification/perception/infeasibility guards are authoritative on the planner response; no extraction pre-pass) with independent rejection/retry, behavior-tree build/rebuild, global wall/simulation deadlines, cancellation at every stage, bounded cleanup/cancellation timeouts, final verification, structured results and timing counters |
| `blackboard.py` / `trace.py` | Namespaced `/executive/<task_id>/*` py_trees blackboard snapshot mirrored per task and cleared on completion/cancellation; JSONL event tracing with node path/status/skill/outcome/scene version/reset generation/recovery/retry/budget/validation/safety/goal verification fields plus text tree/plan/step/recovery snapshots and timeline reconstruction |
| `ros_adapters.py` / `executive_node.py` | Thin lazy async `rclpy` adapters for `PlanTask`, `UpdateScene`, `GetSceneGraph`, `ExecuteSkill`, `GetSkillState`, safety/monitor/diagnostics subscriptions; `ExecuteInstruction` action server, `/bt/snapshot` service, `/executive/status` topic, busy rejection, feedback, cancellation, event-wrapped structured results |

**Behavior-tree/tick semantics:** the tree root is a `py_trees` `Parallel`
(`SuccessOnAll`) combining the plan execution branch with a global guard that
checks cancellation, wall/simulation deadlines, fresh `NOMINAL` simulator and
monitor safety states, and reset-generation consistency. A guard failure stops
the running branch with `INVALID`, which propagates `terminate()` to active
action behaviors and cancels outstanding goals. Every behavior is non-blocking;
actions progress through callback-driven futures polled on ticks. Recoverable
step failures are handled by a bounded recovery selector that consumes
per-task/global budgets and applies the ordered policy chain; symbolic REPAIR
accepts only independently validated remaining plans and rebuilds the remaining
tree without resetting global budgets or repeating completed physical actions.
All action operations carry task/token identity so late results cannot advance
cancelled or newer tasks.

**Runtime revalidation and reconciliation:** before each dispatch the executive
verifies scene freshness/planning usability/reset generation, step catalog
validity and parameters, object bindings/geometry/reachability, current
skill-server holding state (`GetSkillState`), protected-object drift and
preserved constraints. Successful manipulation steps reconcile actual holding
state from skill results; failure reconciliation reads skill holding state and
scene state before recovery. CPU-only execution defaults to
`held_grasp_visual_verification: false`, dispatching pick with
`visual_verification: false`; a proprioceptive pick with no fresh graph update
skips redundant held-grasp visual re-observation and is verified from
proprioceptive hold evidence, while a fresh graph update must still show lift
and place/final verification always requires fresh perception. Postcondition
verification failure triggers re-observation/re-verification (or symbolic
replanning/safe termination) rather than blindly re-executing a completed
physical skill. Final success requires a fresh perception-derived scene graph
and holding state to satisfy the original goal predicates/constraints;
unavailable or carried-over observations remain uncertain.

**Safe termination:** termination actions are configured explicitly
(`termination.authorized_actions`, default retreat while holding) and only
dispatched after checking fresh safety/monitor status, no latched e-stop, a
usable fresh planning scene, remaining task budget, holding policy, and
explicit policy authorization through the existing deterministic skill/motion
pipeline; otherwise the executive stops without motion and reports actual
holding state. Emergency stops are never automatically cleared.

**Evaluation-only fault injection:** `embodied_eval.fault_injection` implements
evaluation-side metadata recording, transport-boundary proxies (temporary
perception failure via `DetectObjects`, invalid planner response via
`PlanTask`, stale/obstacle-mutated scene response via `GetSceneGraph`), plan/
stale-scene corruption helpers, a client for the eval_mode-only
`/sim_eval/inject_fault` service, and evaluation-only simulator hooks for
physical object displacement/velocity disturbance/controlled gripper release.
`sim_node` creates `/sim_eval/inject_fault` only when started with
`eval_mode=true`. Autonomous packages never import `embodied_eval`, never call
`/sim_eval/*`, and infer all failures from ordinary outcomes/observations.

### `embodied_motion` subsystem

`embodied_motion` is a ROS-independent planning/control library with thin ROS
adapters. It never owns live simulation actuators, never imports
`embodied_sim.privileged`, never reads live simulator state, and never writes
live `data.ctrl` or live `qpos`.

| Module | Responsibility |
| --- | --- |
| `configuration.py` | Loads/validates `config/motion.yaml`, `config/safety.yaml`, and reuses `config/robot.yaml` for joint ordering, limits, TCP, and gripper conventions |
| `kinematics.py` | Isolated Menagerie Panda model, verified joint/body mappings, TCP `panda_hand_tcp` FK (position + normalized quaternion/rotation), 6×7 world-frame translational/rotational Jacobian, finite-value/limit checks, singular-value diagnostics |
| `ik_solver.py` | Genuine Mink 1.4.0 differential IK with DAQP, `FrameTask` on the hand frame transformed to the TCP target, `ConfigurationLimit`, `VelocityLimit`, `PostureTask`, optional self-collision avoidance limit, deterministic multi-restart seeding, bounded iterations/timeout, candidate ranking, collision filtering, independent FK verification, typed failures |
| `cartesian_path.py` | Straight-line TCP translation + continuous orientation interpolation, sequential IK seeded from previous solution, joint continuity/limit checks, per-segment collision validation, partial-path labels and completion/error metrics |
| `collision_objects.py` | Typed collision geometry (box, OBB, sphere, cylinder), normalization/validation, provenance (`static_config`, `controlled_fixture`, `perception_estimate`, `carried_estimate`), padding/uncertainty/timestamp, allowed-contact policies, carried attachment |
| `planning_scene.py` | Owns an isolated MuJoCo `MjModel`/`MjData` built from Panda model + known static table geometry + explicit collision objects; add/update/remove/replace/clear/attach/detach/update robot state/update allowed contacts; atomic updates, versioning, reset generation, consistent snapshots |
| `collision_checker.py` | MuJoCo distance-query collision checking against isolated model; self-collision (adjacent parent-child links excluded, never globally disabled), robot-table, robot-obstacle, robot-carried, carried-table/obstacle, carried-unintended-robot; configurable clearances; intermediate-state validation; minimum clearance; narrow allowed-contact filtering |
| `planner_base.py` | Shared goal resolution (joint/pose), scene snapshot consistency, timeout budget sharing across IK candidates/candidates, post-planning validation, typed result construction |
| `rrt_connect.py` | Official OMPL 2.0.3 `RRTConnect` in 7-D joint space, conservative internal validity resolution, validity callback over isolated scene, deterministic shortcutting with independent revalidation, typed failures, lifecycle cleanup |
| `direct_interpolation.py` | Straight joint-space baseline using the same scene, margins, policies, resolution, limits, and post-validation as RRT-Connect |
| `trajectory_timing.py` | TOPPRA 0.6.11 `ParametrizeConstAccel` with `seidel` solver; spline resampling/retry and collision revalidation; position/velocity/acceleration limits; dense sampling; conservative uniform time scaling for discretized and controller-interpolated limits; start/end at rest; typed failures |
| `trajectory_validation.py` | Independent checks of joint ordering, dimensions, finite values, monotonic timestamps, limits, start/end consistency, timing consistency, scene version/reset generation, geometric collision, and controller-reference interpolation at the configured control period |
| `trajectory_executor.py` | Reusable asynchronous `FollowJointTrajectory` client; pre-execution validation, stale-start/scene/reset checks, fresh-safety-status gating before and during execution (`STATE_STALE` if unavailable/non-`NOMINAL`), tighter settling goal tolerance, conservative 25% command timing dilation (unchanged geometric path/tracking limit), feedback desired/actual tracking comparison, tracking threshold cancellation, wall/sim watchdogs, cancellation, e-stop/reset awareness, structured outcomes and metrics |
| `safety_monitor.py` / `safety_monitor_node.py` | ROS-independent monitor logic plus separate ROS process observing `/joint_states`, `/clock`, `/safety/status`, `/diagnostics`; startup/reset grace, immediate and sustained violation policies, warnings, latching, monotonic timestamp/reset-counter ordering, scheduling-gap diagnostics without timer discount, retry policy, guarded `/safety/trigger_estop` calls, separate status/diagnostics publication |
| `motion_service_node.py` | Thin bounded-concurrency services `/motion/solve_ik`, `/motion/plan_joint_path`, `/motion/update_planning_scene` with atomic scene updates, scene-version freshness, typed failures, and no privileged-service access |

**Planning-model isolation and collision policy (D4):** `PlanningScene` builds a
separate MuJoCo model from the pinned Panda XML, the known static tabletop table
geometry matching the simulation (`config/motion.yaml`), and explicitly supplied
`CollisionObject` entries. Future perception estimates will enter through the
same typed API; there is no fallback to simulator ground truth or scenario
seeds. Each planning request captures one immutable scene snapshot/checker and
rejects if the scene version changes before completion. Clearance margins are
configured as `environment_clearance_m = 0.015 m`, `self_clearance_m =
0.008 m`, `carried_clearance_m = 0.012 m` (carried-vs-robot links use the self
clearance; fingers are excluded from carried-vs-robot checks to permit the
intended grasp contact); adjacent parent-child self pairs are excluded with
documented justification. Path and OMPL internal validity resolution derive
from `path_validation_max_step_rad` (effective segment-check resolution ~0.02 rad
or finer; RRT-Connect tightens OMPL's longest-valid-segment fraction to
`min(config_fraction, 0.5*path_step/max_extent)`, ~0.015 rad). Discretized
validation is resolution-dependent, not a continuous-collision proof. Allowed
contacts are narrowly scoped by explicit robot link/group names and object ids
and never leak across requests (context-manager scoped).

**Carried-object policy:** estimated carried geometry attaches to the TCP in
the isolated planning model only (`CarriedObjectAttachment` with documented
`pose_in_tcp`), never in the live simulation. Attach/detach is atomic and
prevents duplicate environment/carried representations; detach restores only an
explicitly supplied environment object. Evidence includes a controlled physical
grasp/transport fixture where robot-only direct interpolation is valid, carried
direct interpolation is rejected, and RRT-Connect finds a valid alternative.

**Planner and timing configuration:** joint bounds and hardware
position/velocity/acceleration limits come from `config/robot.yaml`. OMPL uses
`RRTConnect` range `0.5 rad`, `longest_valid_segment_fraction` config `0.01`
(tightened conservatively based on bounds), simplification enabled (40 seeded
shortcut iterations, revalidated). TOPPRA uses `ParametrizeConstAccel`, `seidel`
solver wrapper, `limit_scale = 0.95`, path resolution `0.015 rad`, validation
step `0.02 rad`, 5 ms sample period, and a conservative controller time scale
(including a 2× tracking-lag buffer) applied uniformly while preserving path
geometry; final trajectories are revalidated against collisions and the actual
Hermite controller reference.

**Controller compatibility:** `embodied_sim` arm trajectory controller now
accepts optional point velocities/accelerations (validated finite/within limits)
and interpolates segments as cubic Hermite curves in which zero endpoint
velocities reduce exactly to the historical zero-velocity smoothstep. The
`TrajectoryValidator` samples the same controller-reference Hermite policy at
the 5 ms control period to verify limit/collision validity before execution.
Planning/execution use wall-clock deadlines for communication/planning and
simulation time for trajectory semantics; the executor uses explicit tighter
goal tolerance (0.015 rad) while validating final error.

**Safety-monitor policy:** the monitor runs as a separate ROS process and never
writes actuators or generates trajectories. It validates seven-joint state
freshness/validity (missing/malformed/nonfinite/wrong-dimension rejected),
position limits with 0.05 rad tolerance, velocity limits scaled by 1.05 plus
0.15 rad/s tolerance, workspace bounds (`x ∈ [0,1]`, `y ∈ [-0.9,0.9]`,
`z ∈ [0,1.4] m`) with 0.02 m warning margin, joint-limit warning margin 0.10 rad,
stale joint-state thresholds (`0.5 s` sim / `1.0 s` wall), clock stall `1.5 s`
wall, startup grace `3.0 s`, reset grace `0.5 s` plus bounded reset-in-progress
grace advertised by `sim_node` diagnostics during model rebuilds,
sustained-violation delay `0.15 s` (for workspace bounds, stale state, clock
stall), evaluation period
`0.02 s`, status publish `20 Hz`, diagnostics `5 Hz`, e-stop retry `0.10 s`.
Immediate conditions include joint position/velocity limits, invalid/nonfinite
state, simulator faults/DEGRADED/FAULT, physics-loop errors, and controller
faults; contact warnings are expected only as defined by the simulator safety
policy. The monitor latches its own request until the simulator's authoritative
`/safety/status` explicitly reports a reset; explicit `/safety/reset` remains
required. Host scheduling gaps are recorded as diagnostics only
(`monitor_scheduling_gap_s` and warning logs); they never discount wall
stream-age timers, shift previous receipt timestamps, reset sustained-fault
onsets, or convert stale data into fresh data. Message ordering is monotonic:
joint-state stamps must strictly increase (duplicate or out-of-order deliveries
are ignored for liveness and state), older safety-status or diagnostics stamps
cannot overwrite newer state, and decreasing reset counters are ignored.
Monitor latch clearing requires an explicit simulator reset counter strictly
increased after the latch was established (or a first post-latch baseline then
a later strict increase), in a generation at least as new as the latch
generation, while the simulator reports `NOMINAL`; ordinary `NOMINAL` status
alone never clears a monitor latch. The monitor attaches its observed
`safety_reset_count` to `/safety/trigger_estop` requests
(`enforce_safety_reset_count=true`, `expected_safety_reset_count`); the
simulator atomically rejects stale e-stop requests whose expected counter no
longer matches, so a delayed request cannot invalidate a newer explicit reset
or safety state. `TrajectoryExecutor` also requires a fresh `NOMINAL` safety
status before and during execution; missing or stale safety status cancels the
active goal and returns `STATE_STALE` instead of authorizing or continuing
motion. It publishes its own `/safety/monitor_status` and
`/motion/safety_monitor/diagnostics` rather than competing with
`/safety/status`. High-rate state subscriptions in scene, perception, and motion
nodes run on dedicated lightweight single-threaded I/O nodes/executors while
their action/service executors remain separate. On hosts with at least eight
available logical CPUs, `sim_node` physics/state threads and the independent
safety monitor are placed on the same lowest logical CPU while CPU-heavy
renderer/llvmpipe threads are kept on the remaining CPUs; this ties their
host-scheduling pauses together without changing safety thresholds. The simulator's diagnostics expose a monotonic explicit safety-reset counter and
reset generation; the monitor uses strict post-latch counter increases with
generation consistency to clear an authoritative reset race without accepting
ordinary `NOMINAL` messages or older diagnostics.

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
| `rendering.py` | Synchronous `CameraRenderer` with mirror `MjData`; default `ProcessRenderingWorker` spawned-process boundary with its own model/mirror/EGL context, immutable value-copied snapshots, latest-frame-only bounded queue, generation/scenario-hash dropping, in-process model reload, bounded startup/shutdown/crash diagnostics and no automatic restart; legacy in-process `RenderingWorker` retained for compatibility/unit tests |
| `trajectory_controller.py` | Joint-name mapping, trajectory validation/interpolation, feedback-based arm controller, tolerance/path/goal checks, outcomes |
| `gripper_controller.py` | Jaw-width convention mapping, actuator command translation, force-limited command handling, reached/stall/timeout states |
| `contact_monitor.py` | Contact pair classification into robot self/table/static/object, gripper-object, object-support, object-object; fault messages include offending body pair and normal force |
| `safety.py` | Thread-safe safety state, latch, fault replacement, explicit reset requiring a safe condition |
| `sim_world.py` | Owns live `MjModel`/`MjData`, scenario state/reset, controllers, single `_write_actuators` writer, TF snapshot, diagnostics, privileged snapshot API |
| `sim_node.py` | ROS 2 wrapper: topics, TF broadcasters, buffered reliable QoS histories, diagnostics, action servers, services, eval-mode-gated ground-truth service, physics thread, dedicated queued dynamic-TF publisher thread, isolated renderer process lifecycle/reset reload, clean shutdown |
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
  physics and publishes state; headless rendering runs by default in a separate
  spawned process (`simulation.rendering.backend: process`) that owns its own
  MuJoCo model, mirror `MjData`, and EGL/OpenGL renderer context. A lightweight
  manager thread exchanges snapshots/frames with the child over a pipe. Action
  callbacks run in a reentrant callback group under a multi-threaded executor;
  services and callbacks never mutate live simulation state outside `SimWorld`'s
  lock.
- **Rendering isolation (D13):** the renderer receives only value-copied
  immutable snapshots (`qpos`, `qvel`, simulation/stamp time, reset generation,
  sequence, scenario name/hash, expected camera pose); it never receives the
  live model/`MjData`, has no ROS/evaluator/privileged interfaces, and never
  writes actuators. The parent queue holds at most one pending latest snapshot,
  increments dropped-superseded counters, and drops frames whose reset
  generation or scenario hash is stale even if they were already in flight.
  Scenario reset sends an in-process model reload to the same renderer process;
  startup failure, timeout, or runtime crash is recorded in diagnostics with
  bounded cleanup and no automatic restart loop, and an explicit scenario reset
  replaces a failed worker. Physics, safety, cancellation, and e-stop paths
  never wait on rendering. The renderer process is pinned to auxiliary CPUs
  (excluding any reserved safety CPU) with forced single-thread math/vision caps
  and two llvmpipe threads; the parent temporarily pins its spawning thread only
  while creating the child so the child inherits the render CPU mask.
- **Reset:** scenario reset cancels active goals (recording reset cancellations),
  restores robot and object initial states, resets controller internal state and
  hold targets, clears stale contact faults while preserving any latched e-stop,
  increments `reset_generation`, and keeps node simulation time globally
  monotonic. Same-scenario/seed resets reuse the compiled model and restore the
  initial state directly; scenario/seed changes rebuild the model while
  publishing a reset-in-progress diagnostic so the independent monitor grants
  bounded reset grace instead of treating the model-swap pause as a stale
  stream. Standalone `SimWorld` can perform deterministic resets
  that restart simulation time at zero. Frames and commands from earlier
  generations are rejected/dropped.
- **Physics timestep:** 0.002 s (verified value retained).

### Controllers and safety

- **Arm action (`/arm_controller/follow_joint_trajectory`):** expects canonical
  ROS joint names `panda_joint1`–`panda_joint7` in any order (all seven required,
  no duplicates/unknown names). It validates finite positions/velocities/
  accelerations/dimensions/timestamps, position limits, velocity/acceleration
  limits, header timestamp age, start state tolerance, and maximum duration.
  Segments use cubic Hermite interpolation with optional point velocities;
  zero-velocity/position-only points reduce exactly to the historical
  zero-velocity smoothstep policy. Feedback carries desired/actual/error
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
- **Hold/stop policy:** on e-stop or cancellation the arm captures its measured
  joint configuration once as the hold target and uses the outer feedback
  controller to hold it (avoiding slow gravity drift); the gripper freezes its
  last command so a held object is not intentionally dropped. This matches the simulated position-servo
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
| `embodied_motion` | `ament_python` | Kinematics, Mink IK, isolated planning scene, collision checks, OMPL/direct planning, TOPPRA timing, validation/execution client, independent safety monitor, motion ROS services | **Implemented & verified** |
| `embodied_perception` | `ament_python` | Grounding DINO/SAM 2.1 integration, isolated inference worker, observation buffer, query/postprocessing/color/region logic, detection/segmentation outputs, ROS perception node | **Implemented & verified** |
| `embodied_scene` | `ament_python` | Calibrated RGB-D reconstruction, 3D localization/geometry, semantic consistency, depth-derived unknown obstacles, tracking, deterministic spatial relations, validated scene graphs, markers, collision conversion, ROS scene node | **Implemented & verified** |
| `embodied_skills` | `ament_python` | Deterministic grasp synthesis, holding/placement logic, reusable geometric manipulation skills, thin `/skills/execute` action server | **Implemented & verified** |
| `embodied_task_planning` | `ament_python` | Deterministic instruction grounding/ambiguity guards, strict symbolic schemas, local Ollama schema-constrained client, symbolic validation, bounded repair, `PlanTask` ROS action node | **Implemented & verified** |
| `embodied_executive` | `ament_python` | Reactive py_trees behavior-tree execution, task lifecycle, blackboard/trace, runtime revalidation, bounded recovery policies, cancellation, safe termination, independent goal verification, ExecuteInstruction/bt snapshot/status interfaces | **Implemented & locally/CI verified (bounded live qualification recorded in testing docs)** |
| `embodied_bringup` | `ament_python` | Launch files (`sim.launch.py`, `motion.launch.py`, `perception.launch.py`, `scene.launch.py`, `skills.launch.py`, `planning.launch.py`, `executive.launch.py`), RViz config, system configuration, environment probe | **Launch/RViz + verified `env_probe`** |
| `embodied_eval` | `ament_python` | Independent evaluation utilities: hashing, versioned trace recording, evaluator-side mask-capable ground-truth client, perception matching/metrics, independent scene localization/geometry/relation/unknown-obstacle metrics, independent planning outcome/symbolic metrics, system metrics/outcome categories and public-scene evaluation, benchmark manifest validation, evaluation-only fault injection proxies/recorder/sim-fault client | **Implemented and verified; resumable bounded runner and manifest tooling in `scripts/validation/`; dedicated ROS `eval_node` not implemented** |

## 5. Architectural decisions

### D1 — Single actuator owner

- **Decision:** `sim_node` (and its `SimWorld` core) exclusively owns MuJoCo
  physics, stepping, joint trajectory execution, gripper control, contact
  monitoring, and live actuator writes; headless RGB-D rendering computation is
  delegated by `sim_node` to an isolated spawned renderer process (D13) that
  receives immutable snapshots and cannot access live simulation state. Only
  `_write_actuators` writes live actuator commands.
- **Status:** Implemented; verified by static checks, runtime action tests, and
  renderer-process boundary/crash-isolation tests.
- **Limitation:** Static checks cover source-level ownership; the renderer
  process boundary uses value-only snapshots and no ROS/actuator interfaces but
  is not a kernel-enforced or adversarial-security sandbox.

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
- **Status:** Implemented in `embodied_perception`: `/perception/detect` is
  event-driven only (no camera-rate inference), uses a bounded synchronized
  observation buffer with freshness/reset checks, and runs real pinned models
  in an isolated worker process. `executive_node` triggers event-driven
  inventory/targeted/per-verification observations at instruction start,
  execution boundaries, failures, recovery and final goal verification; it
  reuses usable current observations and does not run vision continuously.

### D4 — Independent planning state

- **Decision:** Collision-aware motion planning operates on an isolated MuJoCo
  planning model constructed from known static geometry, explicit estimated
  object geometry/poses (including perception-derived collision payloads), and
  legitimate robot state. Planning never mutates live simulation. Carried-object attachment may
  occur only in the isolated planning model for collision checking.
- **Status:** Implemented in `embodied_motion.planning_scene`: each `PlanningScene`
  owns an isolated `MjModel`/`MjData` built from the known Panda XML, known
  static table geometry, and explicitly supplied typed `CollisionObject`
  entries with provenance, padding/uncertainty, timestamp, and versioning.
  Snapshot/version checks reject stale planning/execution; carried attachment is
  isolated only. Tests verify planning/IK do not mutate live `SimWorld` state.
  Live simulation has no object-robot weld or attachment constraints.
  Perception-derived scene graphs convert to explicit motion collision payloads
  (semantic objects, decomposed hollow containers, and conservative unknown-
  obstacle OBBs) with provenance and padding; live ROS validation demonstrated
  scene → planning-scene update → collision-aware plan → execution. Offline
  artifact-replay payloads are rejected as authoritative live planning scenes.
- **Limitations:** Planning scenes consume explicit collision payloads rather
  than automatically subscribing to scene updates; single-view hidden geometry
  and occlusion remain conservative estimates. Collision checking is discretized
  and resolution-dependent, not a continuous proof, and clearance margins are
  not a universal guarantee.

### D5 — Reusable manipulation skills

- **Decision:** Manipulation skills are reusable, parameterized, ROS-independent
  core algorithms behind a thin ROS action interface (`/skills/execute`).
  Catalog: reach, grasp, pick, place, push, stack, release, retreat,
  move_to_perception_pose, and move_home.
- **Status:** Implemented in `embodied_skills`: deterministic grasp/placement
  synthesis, holding-state tracking, isolated-scene carried attachment, stale
  scene/reset rejection, targeted refresh with relocation hints, motion/gripper
  verification, and a thin single-active-skill ROS server. Skills select only
  scene-graph identities, execute through public motion/gripper interfaces, and
  never create live-scene welds or teleport objects. The catalog is exported
  deterministically to `config/skill_catalog.yaml`.
- **Limitations:** Geometric grasp/placement synthesis is single-view and
  conservative; it does not certify force closure or recover arbitrary
  occlusion. CPU-only perception refresh is slow; live verification timing must
  be considered when holding objects. Push retreat backs the tool 0.15 m away
  from the pushed object so it clears conservative robot-exclusion volumes for
  fresh visual verification; support-surface retreat allows only the narrow
  gripper links near the released object and supporting block while continuing
  to collision-check every other pair. Contact-fault diagnostics include the
  offending body pair and normal force. Stack verification requires the stacked
  target to be freshly observed and, when the support is occluded, explicitly
  reuses the prior freshness-validated support geometry (marked carried-over)
  with reconstructed support-plane elevation and midpoint-sampled footprint
  overlap to assert `on_top_of`/`supported_by`. See the public testing/benchmark
  docs for measured controlled-fixture and live pilot results.

### D6 — Deterministic ambiguity handling

- **Decision:** Detect ambiguous referring expressions deterministically and
  request clarification or safely reject; do not trust the LLM alone.
- **Status:** Implemented in `embodied_task_planning`: deterministic
  resolution/guard logic decides multiple matches, missing or uncertain
  observations, underspecified destinations, contradictory constraints,
  unsupported/unsafe requests, holding preconditions, and coarse geometric
  infeasibility before any LLM call. These guards are authoritative; the LLM is
  only invoked for grounded, coarsely feasible `PLAN` requests and its output
  is validated deterministically before acceptance. Ambiguity and rejection
  outcomes contain no executable steps; frozen validation includes dedicated
  ambiguity/missing/uncertain/contradictory/infeasible/unsafe cases and
  independent evaluation checks them.

### D7 — Privileged-state isolation

- **Decision:** Three tiers: autonomous components use camera-derived
  observations, estimated geometry, and legitimate robot proprioception;
  simulation/low-level control may access physics state for control and safety;
  independent evaluator may access privileged object state only in explicit
  `eval_mode`.
- **Status:** Implemented for the simulation/evaluator boundary with static AST
  checks and runtime ROS audits. `GetGroundTruth` server exists only in eval
  mode. `embodied_motion` maintains no privileged-service clients, no scenario
  reconstruction, no live-simulator imports, and no live actuator/qpos writes;
  motion planning and ROS integration tests run with `eval_mode=false` and the
  runtime ROS graph contains no `/sim_eval` service or client. The controlled
  physics-validation/transport fixtures are isolated and use privileged state
  or test-only IK by design where disclosed. `embodied_perception` has static
  boundary checks and no privileged imports or `/sim_eval` clients; its
  runtime ROS graph is verified absent of privileged interfaces. `embodied_scene`
  has static AST boundary tests and runtime `eval_mode=false` ROS graph checks;
  scene graphs are built only from camera-derived observations, TF/joint state,
  and perception results. `embodied_eval.scene_metrics` lives only in the
  evaluator package and computes independent metrics from privileged ground
  truth. Evaluator-only instance masks are exposed only when `sim_node` starts
  with `eval_mode=true`.
- **Limitation:** Architectural boundary, not a complete security sandbox.

### D8 — Reactive behavior-tree execution

- **Decision:** The executive uses behavior trees (`py_trees`; thin custom ROS
  bridge because `py_trees_ros` is not installed) supporting reactive
  conditions, cancellation, bounded retries, re-perception, alternative grasps,
  replanning, and safe termination.
- **Status:** Implemented in `embodied_executive`: deterministic tree
  construction from independently validated plans; non-blocking action polling;
  per-step safety/precondition/freshness/revalidation/skill/postcondition/context
  subtrees wrapped in bounded recovery selectors; global Parallel supervisor
  guard for safety/cancellation/deadlines/reset; configured failure→recovery
  chains with global budgets; skill/holding/scene reconciliation; independent
  fresh-observation goal verification; safe termination gates; namespaced
  blackboard isolation and JSONL traces/snapshots. `py_trees_ros` remains
  absent and unsubstituted (thin custom non-blocking `rclpy` adapters instead).
- **Limitation:** CPU-only live perception is slow; full randomized nominal
  and repeated fault quantitative populations remain deferred to the
  consolidated benchmarking milestone. Bounded development-seed qualification
  passed 13/13 current cases (2 nominal real-model flows and all 11 evaluation
  scenarios, with preserved failed attempts and disclosed harness overrides)
  as documented in TESTING/BENCHMARKS.

### D9 — Spatial reference convention

- **Decision:** Robot-base frame `panda_link0`: `+x` forward/away from robot,
  `+y` left, `+z` up; left/right = ±y; "in front of" = closer to the robot;
  "behind" = farther. Stored in `config/robot.yaml`.
- **Status:** Implemented in `embodied_scene.relations` using the robot-base
  frame transform, with deterministic separation/deadband thresholds, evidence
  output, midpoint-sampled footprint overlap for support relations, and
  independent evaluator ground-truth relation checks; also validated by config
  tests and consistent TF frames.

### D10 — RGB-D convention

- **Decision:** Depth `32FC1` in meters, aligned with RGB; document intrinsics,
  optical frame, extrinsics, depth semantics, invalid depth, optional
  noise/dropout. Prefer direct `sensor_msgs/Image` ↔ NumPy conversion.
- **Status:** Implemented, calibrated, and consumed by `embodied_scene` direct
  NumPy back-projection and instance point-cloud extraction. MuJoCo depth is
  already metric z-depth along the camera viewing axis (no second nonlinear
  conversion). Invalid, non-positive, and out-of-range/background pixels are
  0.0; noise/dropout default to disabled. Camera intrinsics use
  `fx=fy=0.5*H/tan(fovy/2)`, `cx=(W-1)/2`, `cy=(H-1)/2` for pixel-center
  convention. Optical frame is `camera_color_optical_frame` (`z` forward,
  `x` right, `y` down).
- **Limitation:** Software EGL rendering on the CPU-only host limits sustained
  rates to roughly 1–2 Hz depending on resolution.

### D11 — Inference isolation

- **Decision:** Foundation-model/LLM inference and headless rendering must not
  block physics, control, safety monitoring, e-stop, or cancellation. Use
  isolated workers/processes and callback groups plus bounded resource profiles.
- **Status:** `sim_node` isolates physics/state publication from headless
  rendering in a spawned renderer process (D13), with the in-process layout
  isolated to physics/ROS callbacks; action/service callbacks are reentrant and
  bounded. Offline process-rendering verification showed exact RGB/depth/pose/
  calibration/timestamp equivalence to the synchronous renderer with a 0 ms
  parent heartbeat gap during renderer startup/frame work (control process
  14.5 ms), and a `sim_node`-only ROS continuity probe recorded `/clock`/
  `/joint_states`/`/tf` maximum inter-arrival gaps of 32.1/32.0/32.4 ms with
  zero render failures or slow-phase warnings. Perception runs in a dedicated
  spawned worker process with bounded single-request queueing,
  cancellation/timeout termination, and worker restart; concurrent safety
  validation showed responsive clock/joint callbacks and motion/cancel/e-stop
  during real CPU inference. The local symbolic planner runs in its own
  `task_planner_node` process, performs inference in a worker thread outside
  ROS action callbacks, uses single-active-request scheduling (`BUSY`), and
  aborts the in-flight local HTTP socket on cancellation/deadline while
  discarding late responses; it has no motion/actuator/safety clients, so
  inference cannot block physics, control, safety, or e-stop in other nodes.
  Software rendering still increases CPU usage and can add small control jitter
  under load; safety response remained tens of milliseconds in measured tests.

### D12 — Minimal dependency architecture

- **Decision:** Prefer direct MuJoCo, Mink, OMPL integration; no MoveIt 2,
  `ros2_control`, or redundant middleware unless justified. TOPPRA selected as
  the single trajectory timing dependency.
- **Status:** Maintained; no MoveIt 2 or `ros2_control` added. ROS dependencies
  are standard Jazzy packages (`control_msgs`, `sensor_msgs`, `tf2_ros`,
  `diagnostic_msgs`, `rosgraph_msgs`, `geometry_msgs`, `std_msgs`,
  `builtin_interfaces`). `embodied_motion` directly integrates Mink 1.4.0,
  OMPL 2.0.3 (`RRTConnect`), MuJoCo distance queries, and TOPPRA 0.6.11
  (`ParametrizeConstAccel`). `embodied_scene` uses direct NumPy geometry and
  Pydantic graph validation without adding new heavy robotics middleware.

### D13 — Process-isolated headless rendering

- **Decision:** In the validated CPU-only path, `sim_node` performs headless
  MuJoCo EGL/llvmpipe RGB-D rendering in a dedicated spawned child process
  (`multiprocessing` `spawn`, `simulation.rendering.backend: process`,
  `latest_frame_only: true`, positive startup/shutdown timeouts). The child
  reconstructs its own `MjModel` from the compiled scene XML and owns its own
  mirror `MjData` and EGL/OpenGL context; the parent sends only value-copied
  immutable snapshots over a pipe and receives frame bundles. The child has no
  ROS, privileged, evaluator, or actuator interfaces. The parent holds at most
  one latest pending snapshot and rejects frames with stale reset generation or
  scenario hash. Scenario reset reloads the model/context in the same renderer
  process when possible; startup errors/timeouts/crashes are bounded,
  diagnosed, and never auto-restarted in a loop; explicit reset replaces a
  failed worker. The renderer process is pinned away from the reserved safety
  CPU on placement-enabled hosts, inherits forced single-thread math/vision
  caps plus two llvmpipe threads, and ignores `SIGINT` with parent-death
  termination and clean pipe/terminate/kill shutdown.
- **Status:** Implemented and verified offline and in ROS render tests:
  bit-exact RGB/depth and identical camera pose/calibration/timestamps/depth
  statistics relative to the synchronous renderer, latest-only/generation/
  scenario filtering and in-process reload reuse, bounded startup failure/
  timeout/runtime-crash diagnostics with no orphaned process, renderer-crash
  isolation where `sim_node` keeps publishing clock/joint state and responding
  to safety services before explicit reset spawns a fresh renderer process, and
  static boundary checks. On the 8-logical-CPU host, the child thread audit
  showed six threads (including two `llvmpipe` workers) all pinned to CPUs
  1–7 with `LP_NUM_THREADS=2` and single-thread math/vision caps; measured
  startup was 0.60 s (parent wait 1.13 s), 320×240 frame latency 377.0 ms
  versus 378.1 ms direct, child RSS 474.4 MiB, parent heartbeat 0 ms, and a
  `sim_node`-only ROS probe recorded 14 frames at 2.07 Hz with zero failures.
- **Limitation:** Renderer thread caps and CPU placement are bounded but
  software CPU rendering still consumes substantial resources; the isolated
  process adds roughly one renderer-process memory footprint (~474 MiB RSS at
  320×240 in measurement) and ~0.6 s startup. The upstream external WSL2 host
  memory/CPU conditions that prevented full-stack live qualification are not
  changed by process isolation; live stabilization/benchmark execution remains
  blocked until the host has sufficient physical memory/CPU/thermal headroom.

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
3. **Gripper mechanics and friction solver:** the Menagerie tendon actuator
   behaves as a force-limited position servo (range 0–255 corresponding to
   0–0.04 m tendon length / 0–0.08 m total finger displacement). Jaw closing
   force at a 5 cm grasp is approximately 2.5 N in the model; contact physics
   validation uses light (≈0.06 kg) objects with physically reasonable density
   and friction 0.8. The generated scene sets MuJoCo
   `noslip_iterations="2"` so soft frictional contacts do not exhibit
   artificial slow creep under gravity for otherwise stable grasps; genuine
   insufficient-force grasp stress still slips physically and is detected.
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
   default renderer process (D13) holds its own model, mirror `MjData`, and
   renderer context with a latest-frame-only queue; default camera rate is
   1 Hz, with 2 Hz verified at 320×240. In the isolated process measurement,
   child startup was 0.60 s (parent wait 1.13 s), a 320×240 RGB-D frame took
   377.0 ms (RGB 332.0 ms + depth 43.7 ms) compared with 378.1 ms direct, RGB/
   depth/pose/calibration/timestamps matched exactly, child RSS was 474.4 MiB
   (parent 403.2 MiB), and the child ran six threads on CPUs 1–7 with two
   `llvmpipe` threads and `LP_NUM_THREADS=2`.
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
    after `rclpy.init`, cancels active goals, stops physics threads and the
    isolated renderer process (pipe stop request, bounded join, then
    terminate/kill escalation if needed) while the ROS context is valid, and
    then destroys the node/context so clean shutdown exits with code 0, leaves
    no renderer child, and produces no invalid-context publish errors.
11. **Local LLM / perception foundation:** Ollama 0.40.22 + compact Qwen
    models and pinned Grounding DINO Tiny / SAM 2.1 Hiera Tiny CPU inference
    were validated in the foundation. Perception runtime integration uses the
    pinned models locally in an isolated worker; the SAM 2.1 checkpoint's
    `sam2_video` model-type warning is recorded and the verified single-image
    API is used. Local symbolic planning now uses local loopback Ollama
    structured generation with digest verification, request-specific strict
    JSON schemas and deterministic validation; the selected default model,
    prompt/config/catalog hashes and model-comparison evidence are documented
    in [TESTING.md](TESTING.md) and [BENCHMARKS.md](BENCHMARKS.md).
    `py_trees_ros` requires admin apt install.
12. **No MoveIt 2 / ros2_control:** deliberately excluded per D12.
13. **Controller compatibility:** the existing simulation arm controller's
    historical smoothstep interpolation was extended with optional velocity-aware cubic
    Hermite interpolation; position-only/zero-velocity trajectories reproduce
    the original interpolation exactly, while TOPPRA trajectories supply
    velocities/accelerations and are validated against the same controller
    reference at 5 ms sampling. Existing controller/grasp regressions and
    representative cube/cylinder lift fixtures were rerun with unchanged
    behavior.
14. **Collision-checking resolution and margins:** known static table geometry
    matches the simulator (`position [0.45, 0, 0.24] m`, half extents
    `[0.35, 0.45, 0.02] m`). Environment/self/carried clearances are 15/8/12 mm;
    path validation samples at ~0.02 rad and RRT-Connect tightens OMPL internal
    segment validity to roughly 0.015 rad. This is a practical discrete
    guarantee, not a continuous collision proof or a universal tracking-error
    bound.
15. **OMPL lifecycle:** official OMPL 2.0.3 nanobind shutdown leak diagnostics
    may still appear at process exit; bounded repeated planning (30 requests)
    remained stable with `0.016 MiB` RSS delta and 30/30 success.
16. **TOPPRA conservative scaling:** dense timing plus downstream Hermite
    controller-reference validation required uniform conservative time scaling
    (including a 2× tracking-lag buffer); 100/100 final plans timed and
    validated with zero limit violations.
17. **Planner fixture disclosure:** validation obstacles and carried-object
    geometry are explicit controlled scenario fixtures or controlled grasp
    estimates; they are not perception-derived. Controlled transported objects
    are held only through MuJoCo contact/friction in live simulation; carried
    geometry attachment exists only in the isolated planning model.
18. **Safety-monitor validation:** synthetic ROS joint-state injection is used
    to test monitor escalation without modifying live simulation state; the
    monitor calls the authoritative simulator e-stop service and the actual
    trajectory terminates. This is simulation safety infrastructure, not
    hardware-certified safety.
19. **Local symbolic-planning generation:** Ollama structured output with a
    strict JSON schema works reliably for compact CPU models only with compact
    prompts, request-specific skill/destination filtering, and no raw
    pose/table-coordinate union branches; `think=false` is used for Qwen3.
    Deterministic grounding/guards decide ambiguity/infeasibility/unsafety
    before generation. Small CPU models can require bounded repair, so repair
    feedback includes compact exact-grounded requirements and schema-valid
    step patterns while preserving all attempts. Full frozen-set results,
    model comparison, latency/RSS measurements and limitations are recorded in
    [TESTING.md](TESTING.md) and [BENCHMARKS.md](BENCHMARKS.md). Cancellation
    aborts the client request socket and discards late output; Ollama may still
    finish aborted CPU generation internally. This subsystem is simulation-only
    symbolic planning; it does not execute plans or establish hardware safety.

## 7. Safety architecture

- **Implemented in `sim_node`:** contact monitoring, `DEGRADED`/`ESTOP` state
  machine, latched e-stop with hold policy, explicit reset gating, goal
  cancellation, bounded queues, controller path/goal tolerance monitoring,
  diagnostics, and wall-clock timing of e-stop/cancellation response.
- **Implemented independent monitor:** `safety_monitor_node` runs as a separate
  process and observes `/joint_states`, `/clock`, `/safety/status`, and
  `/diagnostics` only; it checks limits, stale/missing/nonfinite state, clock
  stalls, unexpected faults, controller faults, and TCP workspace bounds with
  documented tolerances/grace/hysteresis/latching, and calls the existing
  `/safety/trigger_estop` while publishing separate monitor status/diagnostics.
  Scheduling gaps are diagnostic only and never refresh data or discount
  timers; joint/safety/diagnostics timestamps and reset counters are ordered
  monotonically; latch clearing requires a strictly newer explicit reset
  baseline while `NOMINAL`; guarded e-stop requests reject stale reset-counter
  baselines atomically. The simulator remains the authoritative latch owner;
  explicit `/safety/reset` is still required. It never writes actuators or
  generates trajectories.
- **Implemented executor safety:** `TrajectoryExecutor` validates trajectories
  before sending, checks start/scene/reset freshness and fresh `NOMINAL` safety
  status before and during execution, captures feedback and tracking errors,
  supports cancellation, observes e-stop/reset, and maps actual action results
  to structured outcomes (`SUCCEEDED`, `GOAL_REJECTED`, `INVALID_TRAJECTORY`,
  `STALE_START`, `SCENE_CHANGED`, `TRACKING_ERROR`, `TIMEOUT`, `CANCELLED`,
  `ESTOPPED`, `COLLISION`, `RESET`, `SERVER_UNAVAILABLE`, `STATE_STALE`).
  Unavailable or stale safety information cancels the goal and returns
  `STATE_STALE` rather than authorizing or continuing motion.
- **Measured (final safety experiment, frozen fixture):** cancellation
  end-to-end 0.047 s (reported client latency 0.021 s), e-stop service-to-result
  0.033 s (service response 0.011 s), monitor-injected limit violation → actual
  simulator `ESTOP` 0.099 s (1 request/response, 3.4 ms response latency, 0
  false-positive requests in the nominal observation window), stale state
  stream → monitor-detected `ESTOP` 0.697 s, concurrent planning+rendering
  cancellation 0.066 s. Earlier simulation measurements: e-stop service-to-
  aborted-goal latency 12.7–14.0 ms with camera active, ~12.8 ms with camera
  off; cancellation 19.4–20.2 ms with camera active, ~15.1 ms with camera off.
  Stop-response latencies remain tens of milliseconds and below the 0.5 s
  budget; the stale-stream escalation (`0.697 s`) includes the 0.5 s
  simulation-time stale threshold plus 0.15 s sustained policy and evaluation/
  e-stop round-trip, so it is not a strict 0.5 s end-to-end claim. This is
  simulation safety, not hardware-certified safety.

## 8. Recovery architecture

Recovery is implemented in `embodied_executive` as a bounded, policy-driven
layer over the existing subsystems:

- **Failure→recovery policy (`config/executive.yaml`):** maps actual typed skill
  outcomes and executive revalidation/precondition/planning failures to ordered
  chains of bounded actions: `RETRY`, `REFRESH_SCENE_TARGETED`,
  `REFRESH_SCENE_INVENTORY`, `ALTERNATIVE_GRASP`, `MOTION_REPLAN`,
  `SYMBOLIC_REPLAN`, `CLARIFY`, `SAFE_TERMINATE`, `FAIL`. Safety-critical codes
  (`COLLISION_EVENT`, `ESTOPPED`, `SAFETY_NOT_NOMINAL`, `SAFETY_STALE`,
  `CANCELLED`, `RESET_INVALIDATED`) are fatal: no automatic motion recovery is
  attempted.
- **Bounded budgets:** wall-clock and simulation-time limits, executed steps,
  per-step retry limit, grasp alternatives, scene refresh requests, motion
  replans, symbolic replans (keeping the existing planner ≤2 repairs per call),
  global recovery actions and cancellation timeout are enforced globally and
  never reset when the tree is rebuilt. Exhaustion ends in explicit
  safe-termination/structured failure.
- **State reconciliation:** failures reconcile actual holding state from
  `GetSkillState`/skill results and current scene state; alternative grasps use
  ranked untried candidate indices; symbolic replanning uses `PlanTask` `REPAIR`
  with original instruction/constraints/goals, completed steps, remaining plan,
  observed holding state and structured failure context, then independently
  validates the repaired remaining plan before rebuilding the remaining tree.
  Completed physical steps are never repeated blindly.
- **Targeted re-perception:** scene refresh decisions reuse usable current
  observations; stale/uncertain/missing bindings trigger targeted or inventory
  `UpdateScene` requests within budgets, with composite targeted-graph merging
  and explicit carried-over provenance flags.
- **Safe termination:** optional configured retreat/home motion is authorized
  only when safety/monitor states are fresh and nominal (never while e-stop is
  latched), a fresh usable planning scene exists, remaining budget suffices and
  policy authorizes the action; the motion is planned/validated/executed through
  the existing skill and deterministic motion stack. Otherwise the executive
  stops and reports actual holding state.
- **Cancellation:** accepted at every stage, propagated to active ROS
  actions/operations, bounded by a cancellation timeout, invalidates late
  results by token, and distinguishes cancellation acknowledgement latency
  from action result/cessation and end-to-end task cancellation timing.

## 8a. Unified full-system integration and benchmark architecture

- **Unified bringup (`embodied_bringup/system.launch.py`):** composes the
  validated `sim_node`, independent `safety_monitor_node`, `motion_service_node`,
  `perception_node`, `scene_node`, `skill_server_node`, `task_planner_node`,
  `executive_node` and `system_readiness_probe` in one launch; optional RViz is
  gated by `rviz:=true`. Safe CPU-only defaults include `eval_mode=false`,
  `camera_rate=0.25`, `resource_profile=cpu_only`,
  `planner_model=qwen2.5:1.5b-instruct`, bounded planner/perception/scene
  timeouts, `planner_keep_alive=0s`, auxiliary `nice 10` and configurable
  proprioceptive `held_grasp_visual_verification=config`. On hosts with at
  least eight logical CPUs the simulator physics/state threads and the
  independent safety monitor share a reserved safety CPU (`safety_core_placement`
  `auto`/explicit CPU/disabled) and auxiliary nodes are pinned to the remaining
  CPUs with lower priority (`auxiliary_cpus` auto-derived); smaller hosts fall
  back safely without pinning. Installed package share data resolves the
  complete configuration tree (including profiles and scenarios) from
  `share/embodied_bringup/config` rather than a source checkout; existing
  subsystem launch files remain unchanged and compatible.
- **Readiness and startup ordering:** `system_readiness_node` monitors all
  required action servers (`/perception/detect`, `/scene/update`,
  `/skills/execute`, `/planner/plan_task`, `/executive/execute_instruction`),
  services (`/motion/solve_ik`, `/motion/update_planning_scene`,
  `/scene/get_graph`, `/skills/get_state`, `/bt/snapshot`), best-effort
  `/joint_states`, latched simulator safety status and monitor status; after a
  settle interval it latches `/system/ready` (`std_msgs/Bool`, transient-local)
  and publishes structured `/system/readiness_status` with blocking reasons,
  safety/monitor faults and messages, and failure-category hints. The
  instruction CLI also verifies readiness directly before submitting a goal, so
  clients cannot race action/service startup.
- **User-facing CLI (`scripts/instruction_cli.py`):** submits one instruction
  through `/executive/execute_instruction`, waits bounded, streams progress,
  supports JSON and saved structured results with trace ID/path, handles SIGINT
  cancellation through the action cancel path, and maps outcomes to distinct
  exit codes (0 success, 2 clarification, 3 infeasible, 4 perception-needed,
  5 failed, 6 timeout, 7 cancelled, 8 e-stopped, 9 scene changed, 10
  readiness/error, 64 usage). It exposes no safety/validation/collision/privil-
  eged-boundary disabling options and consumes only public action/result fields.
- **Evaluation boundary and manifest protocol:** `embodied_eval.benchmark_manifest`
  defines strict schema/hash validation for versioned manifests (unique IDs,
  dev/held-out disjointness, split ranges, family/profile consistency, frozen
  hash bindings, archive-on-refreeze) and rejects held-out seeds in development
  execution mode. `embodied_eval.system_metrics` supports evaluator-only
  ground-truth snapshots/traces (`eval_mode=true`) and a public
  `public_scene_graph_fresh_observation` mode (`eval_mode=false`) that consumes
  a fresh post-instruction public scene graph (or fallback public scene update)
  plus geometry/inside-relation checks without privileged interfaces. It
  reports autonomous goal verification/self-report separately from independent
  physical/task success, with explicit denominators including missed/failed
  episodes and safe rejection/failure distinguished from task success.
  `benchmark_manifests.py` and `system_benchmark_runner.py` build/freeze
  manifests and execute bounded resumable batches with preflight checks,
  scheduler-gap evidence, readiness failure categories, explicit `--force`
  requalification preserving older attempts, and compatibility checks.
  `benchmark_protocol_validation.py` statically validates scenario/selector/
  protected-object/instruction/criteria consistency, pre-satisfied goals,
  expected-outcome and fault-probe rules, evaluation-mode metadata and
  documented profile overlaps before execution. The runner consumes the
  committed `config/benchmark_runtime.yaml` profile explicitly, propagates
  single-thread BLAS/OpenMP/OpenCV caps and planner thread count, warms Ollama
  CPU-only options, re-applies Ollama affinity/nice after load, and records
  actual process affinity/nice/threads, per-CPU utilization and ROS stream
  arrival gaps. Aggregated summaries distinguish independent outcome categories
  (task success, clarification/rejection, fault-handling success,
  infrastructure interruption, invalid benchmark case, task failure) with
  separate first-attempt/retry counts, fault-injection metadata presence,
  primary structured host-pause failures, and explicit terminal error outcomes,
  and record CLI invocation separately from confirmed instruction submission.
- **Runtime/static isolation:** `embodied_bringup` runtime modules and launch
  files contain no evaluator/fault-injection imports or privileged interface
  references; `instruction_cli.py` has no privileged clients or dynamic
  execution; the runner/manifest/evaluator modules remain isolated from
  autonomous packages. Runtime audits verify default `eval_mode=false` startup
  exposes no `/sim_eval/*` services/topics and no autonomous node holds
  privileged clients. Evaluation-only ground truth/fault injection exists only
  when explicitly enabled for evaluator tooling. Bounded end-to-end live
  instruction qualification passed on development seed 1012 with
  `eval_mode=false`, real local models, independent public-scene evaluation,
  final safety `NOMINAL` and clean shutdown (no operator resets; prior
  host-stall attempts preserved). The original full-system Smoke 12 v1 profile
  was executed and aggregated in bounded batches (12/12 scheduled terminal, 18
  attempts, host-stall-dominated; per-episode/aggregate results in
  BENCHMARKS.md). Corrected Smoke v2 is protocol-validated; its preserved
  executed hash is `0929837f…`; the refrozen binding after runtime diagnostic
  fixes was `39998020…` (archived), and the final refrozen binding after
  process-isolated rendering changes is `e4c7ebd6…`. The preserved executed
  manifest's bounded live execution attempted seeds
  1001–1003 (3 first attempts, 0 retries) and stopped per bounded host-stall
  rule after three consecutive `HOST_SCHEDULING_STALL`/host-pause monitor
  latches (1001/1002 readiness `joint_state_stale`; 1003 initial-observation
  `ESTOP` on `clock_stall`/`joint_state_stale 2.515 s` with clean supervised
  CLI cancellation/shutdown); aggregation is 3 `infrastructure_interruption`,
  9 `not_run` (seeds 1004–1012 remaining), 0 skills/contact faults/operator
  resets; BLOCKED/PARTIAL; pre-final archived attempt under `5cd763e5…`
  preserved; Section 19 of BENCHMARKS.md. The signal-safe
  `benchmark_runner_supervised.py` wrapper adds outer-signal graceful CLI
  cancellation, bounded escalation and partial-metadata preservation without
  modifying the hash-bound runner or manifests, and records its wrapper path
  and SHA-256 in interruption metadata; all larger benchmark profiles,
  cohorts, ablations and held-out evaluation remain **NOT RUN**.
- **Runtime diagnostics and host-conditioned stabilization gate (failed /
  BLOCKED):** objective runtime issues fixed with regression tests:
  post-read `/proc/<pid>/stat` timestamps in the CPU resource sampler (the
  preserved seed-1003 `peak_tree_cpu_cores=11.546` on 8 CPUs was an accounting
  artifact under a host stall), placement matching for the spawned
  `llama-server` runner process, `TOKENIZERS_PARALLELISM=false` (offline batch
  tokenization created 8 rayon threads without the cap and 0 with it), and
  harness/CLI/evaluator affinity off the reserved safety CPU while keeping the
  launch parent on the full mask. Diagnostics (development seeds, no benchmark
  attempts consumed) measured independent native per-CPU canaries, host
  Windows memory/CPU, guest process/thread affinity/CPU/state, real `/clock`/
  `/joint_states`/`/tf` gaps and safety-monitor events. Host free physical RAM
  (~0.8–1.2 GB at guest idle) fell to 18 MB during startup with host physical
  load 99% and CPU 100%; controlled load produced non-monotonic episodic
  multi-second all-CPU pauses; real model warm-up produced 1.6–2.96 s all-CPU
  canary stalls; and an offline render probe showed `CameraRenderer`
  construction can hold the Python GIL 0.56–1.26 s, blocking same-process
  physics/state publication. The bounded gate failed (startup stream gaps
  3.05–3.16 s, `joint_state_stale` 1.170 s monitor FAULT/ESTOP, CLI exit 5
  before instruction submission, no perception started; shutdown rc 0, no
  leftover processes). That gate identified renderer GIL isolation as the
  in-guest follow-up; no further live attempts were made after gate failure.
  The manifest set was refrozen to bind the diagnostic runtime fixes with zero
  semantic field changes; executed hash `0929837f…` and all run evidence remain
  archived/untouched.
- **Process-isolated rendering implemented and verified (offline/ROS); live
  host-gated stabilization remains BLOCKED:** D13 process-isolated rendering is
  now the validated `sim_node` default (`simulation.rendering.backend:
  process`, bounded startup/shutdown timeouts, latest-frame-only queue). The
  child owns its MuJoCo model/mirror data and EGL context; parents exchange
  immutable value-copied snapshots (including camera pose) and frame bundles,
  filter stale generation/scenario frames, reload the model in the same process
  on reset, expose process/startup/affinity/reload/exit diagnostics, and bound
  crash/shutdown without automatic restart loops. Offline tests verified
  bit-exact RGB/depth and camera pose/calibration/timestamp equivalence,
  0 ms parent heartbeat gap versus 14.5 ms control during startup/frame work,
  0.60 s child startup / 1.13 s parent wait, 377.0 ms frame latency versus
  378.1 ms direct, six child threads on CPUs 1–7, forced `LP_NUM_THREADS=2`
  and single-thread math/vision caps, latest-only/generation/scenario drops,
  reload reuse, startup failure/timeout, SIGKILL-style runtime crash handling,
  and no orphaned child. A `sim_node`-only ROS continuity probe logged 809
  `/clock`, 808 `/joint_states`, and 808 `/tf` messages with maximum gaps
  32.1/32.0/32.4 ms, 14 published frames at 2.068 Hz, zero failures, and no
  slow-phase/traceback events; the ROS crash-isolation test confirmed the
  simulator keeps advancing and safety services respond under 0.5 s after
  renderer `SIGKILL`, with no auto-restart and fresh frames after explicit
  scenario reset. A host-resource preflight using Windows host telemetry, guest
  resources, and the runner scheduler canary was BLOCKED (host free physical
  RAM 1186.5–1309.8 MiB of 15676.8 MiB, physical load 91–92%, commit headroom
  4273.4 MiB of 52488.8 MiB, CPU mean 34.2%/max 49.3%, thermal telemetry
  unavailable; guest MemAvailable 7644.5 MiB, preflight canary 43.7 ms), so no
  full-stack stabilization launch or benchmark episode was attempted. All
  manifests were explicitly refrozen once after final rendering changes with
  zero semantic field differences to bind software hash
  `8f3a304201b00ad3f135aef57a77d56e0e8c539f10eeb7245e918ca26aa7c640`,
  config hash
  `5c0ea901fd800723deef0e08969a5fd5c89f88228f52876d2be0a160cf5b78ab`, and
  Smoke v2 hash
  `e4c7ebd68f18c0532a4c64d896c2297fed604b62e796025f030a3b4dc507e4c8`;
  prior manifest `39998020…`, executed `0929837f…`, pre-final `5cd763e5…`,
  and all run evidence remain archived/untouched. No episodes were executed
  under the final refrozen manifest; larger suites and held-out seeds
  9001–9100 remain **NOT RUN**.

## 9. Verified vs planned summary

| Area | Proposed | Implemented & verified |
| --- | --- | --- |
| ROS packages | 10 packages | 10 buildable packages; `embodied_sim` / `embodied_perception` / `embodied_scene` / `embodied_motion` / `embodied_skills` / `embodied_task_planning` / `embodied_executive` / `embodied_bringup` / `embodied_eval` functional |
| Simulation | MuJoCo Franka Panda tabletop | `sim_node` live physics, scenarios, objects, reset epochs, deterministic hashes, TF, process-isolated RGB-D, actions/services |
| Cameras | Calibrated RGB-D | 640×480 calibrated EGL rendering, `rgb8`/`32FC1` ROS topics, ≤1.504 mm back-projection error |
| Control | Joint trajectory + gripper actions | Feedback Hermite/smoothstep arm controller, gripper width/stall/effort controller, safety hold/cancel/e-stop, validation/execution client |
| Motion planning | FK/IK, isolated scene, OMPL, TOPPRA, Cartesian paths | Implemented and validated on 50+50 frozen cases, carried-object fixture, 40 IK requests, ROS execution 50/50 + 50/50 with zero unintended contacts |
| Safety | Contact monitoring + independent monitor | Contact classes, degraded faults, latched e-stop, explicit reset; separate monitor limits/faults/workspace/stale-state policies with actual e-stop integration |
| ROS motion interfaces | Services + bringup | `/motion/solve_ik`, `/motion/plan_joint_path`, `/motion/update_planning_scene`, `motion.launch.py` with `eval_mode=false` default |
| Privileged boundary | Eval-only ground truth | Isolated provider + eval_mode-gated ROS service + static/runtime checks; motion package isolation checks |
| Evaluation and benchmarking | Independent system evaluator, versioned manifests and resumable runner | Hashing, JSONL traces, evaluator client, component metrics, benchmark manifest validation/hashes, independent system metrics/aggregation (evaluator ground truth and `eval_mode=false` public scene-graph mode) and resumable bounded runner implemented and tested; eval_mode=false startup audit and bounded live qualification passed; full-system Smoke 12 executed and aggregated (host-stall-dominated; 18 preserved attempts, 12/12 terminal); consolidated/deferred/Standard/Extended/ablations/held-out remain **NOT RUN** |
| Perception | Event-driven open-vocabulary detection/segmentation | Implemented `perception_node`, isolated worker, observation buffer, color/region backend, RLE masks, evaluator metrics; 40/40 final ROS scenes validated |
| Scene understanding | RGB-D reconstruction, geometry, tracking, spatial relations, graph, unknown obstacles | Implemented `scene_node` + ROS-independent pipeline, validated offline on recorded observations and live through perception → scene → motion; collision payload converts to isolated planner |
| Manipulation skills | Geometric grasp synthesis + parameterized skill catalog under `/skills/execute` | Implemented and verified: controlled physical fixture 76/80 (95.0%) with all family thresholds met; fresh perception-driven live ROS pilot 5/5 cases and 9/9 skills `SUCCESS` (`eval_mode=false`, runtime boundary clean); bounded live runtime qualification 1/1 episode `SUCCESS` with all evaluator-only physical checks true; frozen 80-episode full-family cohort not executed; full-system benchmarks NOT RUN |
| Local symbolic planning | Deterministic grounding/ambiguity guards, local schema-constrained LLM planning, symbolic validation, bounded repair, `/planner/plan_task` | Implemented and validated: frozen 46-case/20-family development evaluation comparing two compact CPU models with independent evaluator metrics, calibration/tuning evidence, preserved failures/raw outputs, and real-model ROS action validation (success, busy, stale/scene-change rejection, cancellation, timeout, unavailable server/model, boundary audit); no plan execution in this subsystem; see README/TESTING/BENCHMARKS |
| Executive | Behavior-tree execution and autonomous recovery | Implemented and verified by deterministic unit/mock-ROS tests plus bounded genuine live qualification (real models/perception/MuJoCo and eval-only fault scenarios; exact completed outcomes in TESTING/BENCHMARKS); full randomized nominal and repeated-fault populations deferred to consolidated benchmarking |
| Benchmarks | Profiles/splits/families/metrics and versioned frozen manifests | Defined, schema/hash validated and frozen; full-system Smoke 12 executed and aggregated (host-stall-dominated, 1 independent success pre-existing relation, 0 skill executions); consolidated/deferred/Standard/Extended/ablations/held-out NOT RUN |
| CI | GitHub Actions | CPU CI configured; rendering tests run locally |
