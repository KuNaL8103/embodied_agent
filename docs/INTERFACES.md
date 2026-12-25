# ROS 2 Interfaces — embodied_agent

**Status:** `embodied_sim`, `embodied_perception`, `embodied_scene`,
`embodied_motion`, `embodied_skills`, `embodied_task_planning`, and
`embodied_executive` expose the implemented simulation, perception,
scene-understanding, motion, manipulation-skill, local symbolic-planning, and
behavior-tree executive interfaces described in this document. Custom
`embodied_interfaces` messages/services/actions remain provisional v0
definitions. The unified `embodied_bringup/system.launch.py` bringup and
readiness probe compose these nodes; `scripts/instruction_cli.py` is the
user-facing client and benchmark manifests/runner/independent system evaluator
live in isolated evaluator tooling (see Section 7). Motion services require
explicit collision-object inputs and do not query privileged simulator state.
Perception, scene understanding, manipulation skills, local symbolic planning,
and the executive use camera-derived observations, TF/joint state, scene
graphs, and perception outputs only and contain no privileged-service clients
(`eval_mode`-only evaluation interfaces are documented separately).

## 1. Implemented custom interfaces (`embodied_interfaces`)

Build type: `ament_cmake` + `rosidl_default_generators`; verified by `colcon
build` and `colcon test`.

### Messages

| Message | Fields (explicit units/frames/status) |
| --- | --- |
| `SafetyStatus.msg` | `builtin_interfaces/Time stamp`, `string state` (`NOMINAL`, `DEGRADED`, `ESTOP`, `FAULT`), `bool estop_engaged`, `string[] active_faults`, `string message` |
| `TaskStatus.msg` | `stamp`, `string task_id`, `string state` (`IDLE`, `RUNNING`, `SUCCEEDED`, `FAILED`, `CANCELED`, `RECOVERING`), `string current_skill`, `float32 progress` in `[0,1]`, `string message` |
| `ObjectDetection.msg` | `detection_id`, `label` (canonical category), `matched_query`, `model_text_label`, `confidence` in `[0,1]`, `bbox_xyxy[4]` in source-image pixels `[x_min,y_min,x_max,y_max]`, `bbox_area_px`, `mask_valid`, `mask_width`, `mask_height`, `mask_rle_counts[]` (row-major background-first RLE), `mask_area_px`, `mask_area_fraction`, `mask_quality`, `color`, `color_confidence`, `color_unknown`, `color_ambiguous`, `flags[]`, `border_truncated`, `ambiguous`, `ambiguity_reason`, `ambiguity_candidate_ids[]`, `ambiguity_candidate_scores[]`, `source` (`grounding_dino`, `grounding_dino_box_only`, or `classical_region`), `source_observation_id`, `segmentation_failure` |
| `ObjectNode.msg` | `object_id`, `label`, `geometry_msgs/Pose pose` in `SceneGraph.header.frame_id` (`world`), `geometry_msgs/Vector3 size` in meters, `frame_id`, `confidence`, `tracked`, `last_seen`; extended scene fields: `frame_local_detection_ids[]`, `aliases[]`, `color`, `color_confidence`, `color_unknown`, `color_ambiguous`, `node_kind` (`semantic_object`/`unknown_obstacle`/`visual_region`), `is_unknown_obstacle`, `shape`, `yaw_rad`, `yaw_observable`, `yaw_period_rad`, `footprint_center_xy`, `footprint_yaw_rad`, `footprint_length_m`, `footprint_width_m`, `footprint_area_m2`, `volume_m3`, `geometry_valid`, `geometry_quality`, `geometry_rejection_reasons[]`, `flags[]`, `semantic_confidence`, `identity_confidence`, `position_uncertainty_m`, `dimension_uncertainty_m`, `partial_observation`, `occlusion_boundary_fraction`, `visibility_state` (`VISIBLE`/`OCCLUDED`/`UNOBSERVED`), `tracking_state` (`TENTATIVE`/`CONFIRMED`/`LOST`/`STALE`), `source_observation_id`, `timestamp_s`, `support_surface`, `support_height_m`, `candidate_graspable_width_m`, `manipulation_eligible`, `collision_relevant`, `interior_json`, `measured_quantities_json`, `inferred_quantities_json`, `point_cloud_sample_json`, `manipulation_ineligibility_reasons[]` |
| `SpatialRelation.msg` | `subject_id`, `predicate` (`left_of`, `right_of`, `in_front_of`, `behind`, `near`, `inside`, `on_top_of`, `supported_by`, `larger_than`, `smaller_than`, `obstructing`), `object_id`, `confidence`, `status` (`ASSERTED`/`UNCERTAIN`/`UNKNOWN`), `evidence_json` |
| `SceneGraph.msg` | `std_msgs/Header header`, `scene_id`, `ObjectNode[] objects`, `SpatialRelation[] relations`; metadata: `schema_version`, `scene_version`, `reset_generation`, `observation_id`, `observation_timestamp_s`, `completion_timestamp_s`, `frame_id`, `robot_base_frame`, `scene_freshness` (`CURRENT`/`STABLE_AGED`/`STALE`/`RESET_INVALIDATED`/`TF_UNAVAILABLE`), `planning_usable`, `scene_quality` (`NOMINAL`/`UNCERTAIN`/`DEGRADED`/`INVALID`), `processing_status` (`OK`/`DEGRADED`/`FAILED`), `source_mode` (`live_ros`/`offline_artifact_replay`/`synthetic_fixture`), `config_hash`, `table_plane_json`, `obstacle_summary_json`, `relation_summary_json`, `tracking_summary_json`, `rejected_detections_json`, `stage_timings_json`, `warnings_json`, `known_limitations_json`, `abstentions_json`, `metadata_json` |

### Actions

| Action | Goal | Result | Feedback |
| --- | --- | --- | --- |
| `DetectObjects` | `mode` (`INVENTORY`/`TARGETED`), `queries[]`, `instruction`, `return_debug_image`, `observation_id` (empty selects latest eligible committed bundle), `timeout_sec` (0 uses configured default), `box_threshold_override`, `text_threshold_override`, `resource_profile` | `success`, `completion_status` (`SUCCESS`/`EMPTY`/`PARTIAL`/`FAILED`/`TIMEOUT`/`CANCELLED`/`STALE_OBSERVATION`), `stamp`, `frame_id`, `source_observation_id`, `image_width`, `image_height`, `reset_generation`, `requested_queries[]`, `processed_queries[]`, detector/segmenter model IDs and revisions, `resource_profile`, `device`, `ObjectDetection[] detections`, `warnings[]`, `errors[]`, `failure_code`, `failure_message`, `stage_timings_json`, `ambiguity_json`, `metadata_json`, `error_message` | `phase` (`WAITING_FOR_OBSERVATION`, `LOADING_DETECTOR`, `LOADING_SEGMENTER`, `DETECTING`, `SEGMENTING`, `FILTERING`, `CLASSIFYING_COLOR`, `FINALIZING`), `progress` (reserved 0.0) |
| `UpdateScene` | `reason`, `force_refresh`, `mode` (`INVENTORY`/`TARGETED`; empty uses configured default), `queries[]`, `manipulation_hint_json` | `success`, `SceneGraph graph`, `error_message`, `completion_status` (`SUCCESS`/`FAILED`/`CANCELLED`/`STALE_OBSERVATION`), `failure_code`, `graph_json` (schema-validated full JSON), `collision_scene_json` (motion `UpdatePlanningScene`-compatible payload), `metadata_json`, `llm_view_json` | `phase` (`CAPTURING_OBSERVATION`, `REQUESTING_PERCEPTION`, qualitative labels; `progress` 0.0) |
| `ExecuteSkill` | `skill_name` (catalog only: `reach`, `grasp`, `pick`, `place`, `push`, `stack`, `release`, `retreat`, `move_to_perception_pose`, `move_home`), `target_object_id`, `reference_object_id`, `placement_relation`, `target_pose`, `use_target_pose`, `parameters_json` (Pydantic-validated parameters), `expected_scene_version`, `expected_reset_generation`, `require_reset_generation`, `timeout_s`, `grasp_candidate_index`, `allow_scene_refresh` | `success`, `skill_name`, `message`, `outcome` (typed outcome code), `details_json`, `holding_state_json`, `scene_version`, `reset_generation`, `effects_json`, `trace_id`, `trace_path`, `stage_timings_json`, `final_observation_id` | `phase`, `progress`, `target_object_id`, `status`, `failure_information` |
| `PlanTask` | `mode` (`EXTRACT_QUERIES`/`PLAN`/`REPAIR`), `instruction`, `scene_graph_json`, `previous_plan_json`, `failure_context`, `holding_state_json`, `scene_reference`, `request_id`, `expected_scene_version`, `expected_reset_generation`, `require_reset_generation`, `allow_clarification_request`, `timeout_s` | `success`, `mode`, `result_json` (schema-validated JSON; never executable code/commands), `error_message`, `outcome` (`PLAN`/`NEEDS_CLARIFICATION`/`PERCEPTION_NEEDED`/`INFEASIBLE`/`PLANNING_FAILED`/`CANCELLED`/`ERROR`), `plan_json` (validated plan only when `outcome == PLAN`), `queries_json`, `clarification_json`, `validation_report_json`, `error_code`, `repair_count`, `model_id`, `timing_json`, `trace_id`, `request_id` | `phase`, `progress`, `instruction`, `allow_clarification_request`, `request_id`, `status` |
| `ExecuteInstruction` | `instruction`, `instruction_id`, `allow_clarification_request`, `resource_profile`, `execution_options_json` (strict optional overrides: `recovery_enabled`, `closed_loop_verification`, `max_task_wall_s`; safety/validation-disabling or reserved `validator_enabled=false` overrides rejected), `timeout_s` | `success`, `task_id`, `instruction_id`, `status` (`SUCCESS`/`NEEDS_CLARIFICATION`/`INFEASIBLE`/`PERCEPTION_NEEDED`/`FAILED`/`TIMEOUT`/`CANCELLED`/`ESTOPPED`/`SCENE_CHANGED`), `error_code`, `message`, `clarification_question`, `clarification_json`, `plan_json`, `steps_json`, `goal_verification_json`, `safety_outcome_json`, `timing_json`, `recovery_summary_json`, `completed_steps`, `failed_steps`, `recovery_attempts`, `trace_id`, `trace_path` | `state` (`RUNNING`/`RECOVERING`/`COMPLETED`), `stage`, `bt_status`, `current_skill`, `step_index`, `recovery_action`, `progress`, `failure_reason`, `message` |

### Services

| Service | Request | Response | Notes |
| --- | --- | --- | --- |
| `ResetScenario` | `scenario_id`, `seed`, `enable_eval_mode` | `success`, `message` | Implemented on `sim_node`; `enable_eval_mode` must match startup `eval_mode`; message includes scenario hash, config hash, simulation time, reset generation transition, and safety state |
| `TriggerEstop` | `reason`, optional `enforce_safety_reset_count`, `expected_safety_reset_count` | `success`, `message` | Implemented on `sim_node`; latches `ESTOP`; when guarded, a request whose expected reset counter differs from the current counter is rejected atomically so delayed e-stop requests cannot invalidate a newer explicit reset/state |
| `ResetSafety` | `reason` | `success`, `message` | Implemented on `sim_node`; requires no active goals, low velocities, and no active contact faults |
| `SolveIK` | `target_pose`, `seed_joint_positions[]`, `frame_id`, `position_tolerance_m`, `orientation_tolerance_rad`, `max_iterations`, `timeout_sec`, `number_of_restarts` | `success`, `joint_positions[]`, `position_error_m`, `orientation_error_rad`, `message`, `failure_reason`, `solve_time_sec`, `restarts_used`, `iterations` | Implemented on `motion_service_node`; TCP pose `panda_hand_tcp` in `world`/`panda_link0`/`robot_base`; zero tolerance/timeout/iteration/restart fields use configured defaults |
| `PlanJointPath` | `start_joint_positions[]`, `goal_joint_positions[]`, `timeout_sec`, `target_pose`, `frame_id`, `use_pose_goal`, `planning_backend`, `expected_scene_version` | `success`, `trajectory_msgs/JointTrajectory trajectory`, `message`, `failure_reason`, `planning_backend`, `scene_version`, `reset_generation`, `planning_time_sec`, `timed_trajectory`, `waypoint_count`, `path_length`, `min_sampled_clearance_m`, `geometric_path[]` | Implemented on `motion_service_node`; joint or pose goal (`rrt_connect` or `direct_interpolation`), returns timed trajectory + flattened geometric path; `expected_scene_version=0` skips exact-version check |
| `UpdatePlanningScene` | `scene_graph_json`, `remove_missing` | `success`, `message`, `scene_version` | Implemented on `motion_service_node`; atomic validated update of isolated planning scene (D4); accepts `UpdateScene` `collision_scene_json` payloads and rejects `source_mode="offline_artifact_replay"` as non-authoritative live planning input |
| `GetSceneGraph` | `request_id`, `require_planning_usable` | `available`, `SceneGraph graph`, `message`, `graph_json`, `planning_usable`, `freshness_state`, `scene_version`, `reset_generation` | Implemented on `scene_node`; returns latest graph (including reset-invalidated graphs with `planning_usable=false`), supports requiring planning-usable freshness |
| `GetBehaviorTreeSnapshot` | `task_id` (empty returns active/latest snapshot) | `available`, `task_id`, `tree_status`, `snapshot_text`, `snapshot_json`, `context_json` (public bounded context summary), `trace_id`, `message` | Implemented on `executive_node` at `/bt/snapshot`; read-only behavior-tree text/JSON snapshot and public execution-context view; no mutable internal state |
| `GetSkillState` | `request_id` | `available`, `holding_state_json`, `scene_version`, `reset_generation`, `busy`, `active_skill`, `message` | Implemented on `skill_server_node` at `/skills/get_state`; read-only skill holding/scene-session reconciliation state used by the executive before planning and between steps |
| `InjectSimFault` | `fault_type` (`displace_object`, `set_object_velocity`, `open_gripper`), `object_id`, `position_m[]`, `orientation_xyzw[]`, `linear_velocity_m_s[]`, `angular_velocity_rad_s[]`, `duration_s`, `reason` | `success`, `message`, `reset_generation`, `sim_time_s`, `details_json` | Implemented on `sim_node` **only when `eval_mode=true`** at `/sim_eval/inject_fault`; evaluation-only physical fault injection (displacement/velocity disturbance/controlled gripper release). Autonomous packages never reference or call it; evaluation tooling records separate injection metadata |
| `GetGroundTruth` | `object_ids[]`, optional exact `image_stamp` + `reset_generation`, `include_instance_masks` | `success`, `object_ids[]`, `labels[]`, `geometry_msgs/Pose[] poses`, `categories[]`, `colors[]`, `visibility_groups[]`, `visible_fraction[]`, `border_truncated[]`, `mask_rle_offsets[]`, `mask_rle_counts[]`, `mask_width`, `mask_height`, `stamp`, `frame_id`, `reset_generation`, `message`, `object_metadata_json[]`, `target_regions_json[]` | Implemented on `sim_node` **only when `eval_mode=true`**; absent by default; privileged evaluation only. Legacy `object_ids[]`-only calls preserve pose-list behavior and populate category/color plus evaluation metadata (static flag, geometry, world velocity); mask-capable calls render instance masks from the exact cached observation snapshot (`stamp` + `reset_generation`) and include marked-region entries. Target-region geometry (name, center, size, color) is returned for independent physical evaluation |

## 2. Implemented `sim_node` interfaces

### Topics and QoS

| Topic | Type | Publisher | Rate | QoS | Notes |
| --- | --- | --- | --- | --- | --- |
| `/clock` | `rosgraph_msgs/msg/Clock` | `sim_node` | every 0.01 s sim (100 Hz sim) | Reliable, volatile, keep-last depth 10 | Monotonic across scenario resets |
| `/joint_states` | `sensor_msgs/msg/JointState` | `sim_node` | every control tick | Best-effort, volatile, depth 10 | Names: `panda_joint1..7`, `panda_finger_joint1..2`; positions/velocities; effort empty |
| `/tf` | `tf2_msgs/msg/TFMessage` | `sim_node` | every control tick | TF2 `TransformBroadcaster` default (reliable volatile depth 100) | Robot link chain, fingers, `world`→`camera_link` |
| `/tf_static` | `tf2_msgs/msg/TFMessage` | `sim_node` | once at startup | Reliable, transient-local, depth 100 | `world`→`panda_link0`, `world`→`table`, `panda_hand`→`panda_hand_tcp`, `camera_link`→`camera_color_optical_frame` |
| `/camera/color/image_raw` | `sensor_msgs/msg/Image` | `sim_node` (isolated renderer process) | configurable; default 1 Hz | Best-effort, volatile, depth 1–2 | Encoding `rgb8`; frame `camera_color_optical_frame` |
| `/camera/depth/image_raw` | `sensor_msgs/msg/Image` | `sim_node` (isolated renderer process) | same timestamp as RGB | Best-effort, volatile, depth 1–2 | Encoding `32FC1`, little-endian, meters z-depth along camera axis, aligned with RGB, frame `camera_color_optical_frame` |
| `/camera/color/camera_info` | `sensor_msgs/msg/CameraInfo` | `sim_node` (isolated renderer process) | same observation | same as RGB | Pinhole `K`/`P`, `D` zeros, `plumb_bob`, same stamp/frame as image |
| `/camera/depth/camera_info` | `sensor_msgs/msg/CameraInfo` | `sim_node` (isolated renderer process) | same observation | same as depth | Same calibration as color because depth is aligned |
| `/diagnostics` | `diagnostic_msgs/msg/DiagnosticArray` | `sim_node` | 1 Hz wall | Reliable, volatile, depth 10 | `simulation`, `simulation_timing`, `controllers`, `safety`, `rendering` statuses; no object poses/identities |
| `/safety/status` | `embodied_interfaces/msg/SafetyStatus` | `sim_node` | on change + 20 Hz sim heartbeat | Reliable, transient-local, depth 1 | Late subscribers receive latest latched state |

**Synchronization:** RGB, depth, color camera info, depth camera info, and
robot state/TF share the same simulation timestamp for each observation (TF and
`/joint_states` are published each control tick, so the transform for the image
timestamp is available). Observation age and freshness are reported in
diagnostics. Frames from earlier reset generations or scenario hashes are
dropped. Scenario reset clears pending render requests and sends a model/context
reload to the same isolated renderer process when possible; if the renderer is
failed, explicit reset replaces it with a fresh process. Scenario reset preserves
the simulation clock monotonically and increments `reset_generation`.

**Isolated renderer boundary:** the validated configuration uses
`simulation.rendering.backend: process` with `latest_frame_only: true` and
positive `startup_timeout_s`/`shutdown_timeout_s`. The spawned renderer owns its
own `MjModel`/mirror `MjData` and EGL context, receives value-copied immutable
snapshots (`qpos`, `qvel`, simulation/stamp time, reset generation, sequence,
scenario name/hash, expected camera pose), and has no ROS, actuator, privileged,
or evaluator interfaces. It returns `FrameBundle` RGB-D data and identities
through a bounded single-pending-snapshot queue; renderer startup failure,
timeout, reload failure, or runtime exit is surfaced as diagnostics rather than
stalling `sim_node`, with bounded shutdown and no automatic restart loop.

**Camera intrinsics:** configured resolution 640×480, vertical `fovy=45°`:
`fx = fy = 0.5 * H / tan(fovy/2) = 579.4113`, `cx = (W-1)/2 = 319.5`,
`cy = (H-1)/2 = 239.5`. Pixel centers are at integer `(u, v)` coordinates.
`CameraInfo.k = [fx, 0, cx, 0, fy, cy, 0, 0, 1]`;
`CameraInfo.p = [fx, 0, cx, 0, 0, fy, cy, 0, 0, 0, 1, 0]`;
`CameraInfo.d = [0, 0, 0, 0, 0]`, `distortion_model = "plumb_bob"`.
Depth semantics: MuJoCo already returns metric depth along the camera viewing
axis (z-depth); no second nonlinear conversion is applied. Non-finite,
non-positive, and out-of-range/background pixels (> `max_range_m`, default 5 m)
are published as `0.0` (invalid). Optional Gaussian noise and dropout default to
disabled.

### Actions

#### `/arm_controller/follow_joint_trajectory` (`control_msgs/action/FollowJointTrajectory`)

- **Input:** `trajectory.joint_names` must contain all seven arm joint names
  `panda_joint1`–`panda_joint7` in any order (unknown/duplicate/missing names
  rejected with `INVALID_JOINTS = -2`). Positions must be finite and within
  configured joint limits. Point `time_from_start` values must be finite and
  strictly increasing; the first point at `t=0` must match the current state
  within `start_tolerance_rad` (0.02 rad), otherwise `INVALID_GOAL = -1`. A
  nonzero trajectory header stamp older than 0.5 s or more than 5 s in the
  future is rejected with `OLD_HEADER_TIMESTAMP = -3`.
- **Supported interpolation:** cubic Hermite between consecutive waypoints
  (with an implicit segment from current state to the first point when its time
  > 0). Optional point `velocities` and `accelerations` are accepted when their
  lengths match the joint count; they must be finite and within physical Franka
  limits (`[2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61] rad/s`,
  `[15.0, 7.5, 10.0, 12.5, 15.0, 20.0, 20.0] rad/s²`). Velocities define Hermite
  endpoint derivatives; zero-velocity or position-only points reproduce exactly
  the historical zero-velocity smoothstep interpolation. Analytic peak segment
  velocity/acceleration bounds are checked against the limits; violations return
  `INVALID_GOAL`. Trajectory duration must not exceed 30 s. Component tolerance
  entries are rejected; output/feedback uses position fields.
- **Tolerances:** default path tolerance 0.15 rad, default goal tolerance
  0.03 rad, default goal-time tolerance 2.0 s; optional `path_tolerance` /
  `goal_tolerance` per-joint position entries override defaults (unspecified
  entries use defaults). Goal-time tolerance must be in `[0, 10]` s.
- **Execution:** desired samples are converted to actuator position commands
  through the single writer with outer PI feedback (`kp=0.5`, `ki=2.0`,
  integral clamped ±0.1 rad, outer correction clamped ±0.1 rad) on the Menagerie
  position servos. Feedback publishes desired/actual/error positions and
  velocities at 20 Hz simulation time.
- **Result codes:** `SUCCESSFUL = 0`, `INVALID_GOAL = -1`, `INVALID_JOINTS = -2`,
  `OLD_HEADER_TIMESTAMP = -3`, `PATH_TOLERANCE_VIOLATED = -4`,
  `GOAL_TOLERANCE_VIOLATED = -5`. Success requires actual measured joint state
  within goal tolerance at trajectory end (or within the goal-time tolerance
  window); elapsed time alone is not success. Path tolerance violation aborts
  immediately with measured-position hold. Cancellation returns a `CANCELED`
  goal state with measured-position hold. E-stop aborts with `INVALID_GOAL` and
  message `emergency stop interrupted trajectory execution`. Scenario reset
  cancels active goals (`ABORTED`, message mentions reset). Concurrent arm goals
  are rejected (`ABORTED`, `INVALID_GOAL`, message mentions concurrent); one
  active arm goal and one active gripper goal may coexist.

#### `/gripper_controller/gripper_cmd` (`control_msgs/action/GripperCommand`)

- **Position convention:** `command.position` is total finger displacement
  `finger_joint1 + finger_joint2` in `[0.0, 0.08] m`. Physical inner pad gap =
  position + `0.003 m`. Linear mapping to tendon actuator command
  `[0, 255]`.
- **Effort semantics:** `max_effort = 0.0` uses the full configured actuator
  command (`ctrl = 255 × width/0.08`). For `0 < max_effort <= 100 N`, the
  controller caps the commanded tendon force to `±max_effort` using the
  Menagerie actuator force law (`F = gain·ctrl - 100·L - 10·L̇` with
  `L = 0.5·(finger_joint1 + finger_joint2)`). Negative, non-finite, or > 100 N
  requests are rejected. This is simulated tendon force limiting, not force
  control of a real gripper.
- **Goal policy:** invalid position/effort, concurrent gripper goal, or safety
  state other than `NOMINAL` causes `ABORTED` with `position` set to current
  width, `stalled=false`, `reached_goal=false`. Reaching within 0.003 m returns
  `SUCCEEDED` with `reached_goal=true`, `stalled=false`. Contact/effort stall
  before reaching target returns `SUCCEEDED` with `stalled=true`,
  `reached_goal=false` and holds the last command (stable grasp contact is not
  proof of object retention). Timeout (default 3 s simulation time) aborts.
  Cancellation freezes the last command and returns `CANCELED`. E-stop freezes
  the last command and aborts. The `GripperCommand` action has no feedback
  message; results report `position`, `effort`, `stalled`, `reached_goal`.

### Services

- **`/sim/reset_scenario`** (`embodied_interfaces/srv/ResetScenario`): cancels
  active goals, restores configured robot/object states, resets controllers,
  increments reset generation, preserves latched `ESTOP` until explicit safety
  reset, and keeps node simulation time monotonic. `scenario_id=""` resets the
  current scenario name. `enable_eval_mode` must equal the node's startup
  `eval_mode` or the request is rejected.
- **`/safety/trigger_estop`** (`TriggerEstop`): latches `ESTOP`, interrupts active
  goals, holds arm at measured position, freezes gripper command, rejects new
  incompatible goals, publishes latched safety status. Requires explicit
  `/safety/reset`. Optional guarded fields (`enforce_safety_reset_count`,
  `expected_safety_reset_count`) atomically reject stale requests whose expected
  safety-reset counter no longer matches the simulator's current counter.
- **`/safety/reset`** (`ResetSafety`): clears `ESTOP` and dynamic faults only if
  no active goals, arm/finger velocities are stopped, and no contact faults are
  active; otherwise returns `success=false` with diagnostics message.
- **`/sim_eval/get_ground_truth`** (`GetGroundTruth`): created only when
  `eval_mode=true`; accepts empty `object_ids` for all objects or a subset;
  returns ids, labels, categories, colors, body-origin poses in `world`,
  simulation/generation metadata in `message`, per-object static/geometry/
  velocity JSON metadata, and target-region geometry JSON; unknown ids return
  `success=false`. Autonomous packages are statically forbidden from referencing
  this interface.

### TF hierarchy

```text
world
├── table                              (static)
├── panda_link0                        (static)
│   └── panda_link1 → ... → panda_link7 (dynamic)
│       └── panda_hand                 (dynamic)
│           ├── panda_hand_tcp         (static, xyz 0 0 0.1034 m)
│           ├── panda_leftfinger       (dynamic)
│           └── panda_rightfinger      (dynamic)
└── camera_link                        (dynamic; extrinsics may change on reset)
    └── camera_color_optical_frame     (static; x right, y down, z forward)
```

Each frame has one parent; quaternions are normalized (`x, y, z, w`). Movable
object frames are never published. Camera extrinsics are dynamic TF because
scenario resets may randomize camera position/target.

### Diagnostics fields (no privileged object coordinates/identities)

- `simulation`: state, scenario name, seed, scenario hash, config hash, sim
  time, reset generation, model version, eval mode, reset-in-progress flag
  (used by the independent safety monitor to grant reset grace during model
  rebuilds).
- `simulation_timing`: physics timestep/steps, physics steps per wall second,
  control steps, simulation/wall control frequency, real-time factor target and
  achieved, control-loop jitter mean/max, elapsed sim/wall time, physics loop
  error.
- `controllers`: arm/gripper controller states, active goal IDs, gripper width
  and effort, last arm metrics summary.
- `safety`: safety state, e-stop engagement, active fault categories, e-stop /
  cancel latencies, anonymized contact counts and gripper-object contact force
  aggregates.
- `rendering`: camera target rate/resolution, frames published/dropped/failures
  (`camera_frames_dropped_generation`, `camera_frames_dropped_scenario`,
  `render_frames_dropped_superseded`, `render_frames_dropped_stale_generation`),
  render queue depth/busy/pending, `render_backend`, `render_process_id`,
  `render_worker_ready`, `render_worker_alive`, `render_startup_failed`,
  `render_startup_error`, `render_startup_s`, `render_failures`,
  `render_last_error`, `render_last_exit_code`, `render_reload_count`,
  `render_last_reload_s`, `render_worker_affinity`,
  `render_frames_rendered`, `render_frames_published`,
  `render_requests_received`, RGB/depth/total latencies, observation age
  (sim/wall), achieved publish rate.

## 3. Implemented perception, scene, and motion interfaces

### Motion service compatibility and semantics

All three services are served by `motion_service_node` with a bounded
concurrency semaphore (`max_concurrent_plans = 2` by default; excess requests
fail with `PLANNER_BUSY`). Planning requests operate on one immutable scene
snapshot/version; a scene mutation during a request fails with `SCENE_CHANGED`.
Motion services use `use_sim_time=false` for planning wall-clock deadlines,
while `/joint_states` timestamps and diagnostics reset generations are tracked
from the simulation. Structured `failure_reason` values are strings such as
`NONE`, `INVALID_INPUT`, `INVALID_POSE`, `INVALID_FRAME`, `INVALID_SEED`,
`INVALID_START`, `INVALID_GOAL`, `START_IN_COLLISION`, `GOAL_IN_COLLISION`,
`IK_FAILED`, `TIMEOUT`, `NO_PATH`, `INVALID_PATH`, `SCENE_CHANGED`,
`PLANNER_BUSY`, `COLLISION_DETECTED`, `INVALID_TRAJECTORY`, `INFEASIBLE_TIMING`,
`VELOCITY_LIMIT_VIOLATION`, `ACCELERATION_LIMIT_VIOLATION`, and backend errors.

**`/motion/update_planning_scene` JSON payload:** `scene_graph_json` is either a
JSON object with optional fields `objects[]`, `remove_object_ids[]`,
`clear_dynamic`, `replace`, `carried_object`, `detach_carried`, and
`allowed_contacts[]`, or a bare JSON list of objects. `remove_missing=true`
(or `clear_dynamic`/`replace`) replaces the explicit object set atomically. Each object
uses the typed schema: `object_id`, `geometry_type` (`box`, `obb`, `sphere`,
`cylinder`), `position_m[3]`, optional `orientation_xyzw[4]` (normalized),
`frame_id` (`world`, `panda_link0`, `robot_base`), `size_m[3]` for box/OBB,
`radius_m` for sphere/cylinder, `height_m` for cylinder, optional `padding_m`,
`uncertainty_m`, `timestamp_s`, `source`
(`static_config`, `controlled_fixture`, `perception_estimate`,
`carried_estimate`), and `metadata`. `carried_object` contains either a
collision object plus required `pose_in_tcp`, or `{collision_object, pose_in_tcp}`;
attaching a carried object that duplicates an environment object is rejected.
Allowed contacts contain `context_id`, `robot_links[]` (configured link names or
aliases `fingers`, `palm`, `forearm`), `object_ids[]`, and optional `reason`.
Updates are validated atomically; invalid payloads return `success=false` with
the previous scene version unchanged.

**Planning-scene isolation/provenance:** the planning model includes only the
pinned Panda and configured static table; all movable obstacles enter through
the explicit payload above. The node listens to `/joint_states` for legitimate
current robot configuration and `/diagnostics` for reset generation; it does
not read simulator ground truth, scenario seeds, or live `MjData`. Scene
version increments on accepted updates; `PlanJointPath` reports the version and
reset generation used. `UpdatePlanningScene` returns the new version on success
or the unchanged current version on failure.

### Implemented safety-monitor interfaces

`safety_monitor_node` runs as a separate process and publishes:

| Topic | Type | QoS | Notes |
| --- | --- | --- | --- |
| `/safety/monitor_status` | `embodied_interfaces/msg/SafetyStatus` | Reliable, transient-local, depth 1 | Monitor-owned status (`NOMINAL`, `WARNING`, `FAULT`, `ESTOP`); message includes `sim_estop`/`estop_required`/warnings/reason and notes simulator authority |
| `/motion/safety_monitor/diagnostics` | `diagnostic_msgs/msg/DiagnosticArray` | Reliable, volatile, depth 10 | Status name `safety_monitor`; keys include state, estop flags/faults/warnings/conditions, e-stop request/response counts, detection-to-request and response latencies, simulator authoritative state, and TCP/stamp-age metrics |

It consumes `/joint_states`, `/clock`, `/safety/status`, and `/diagnostics` with
configurable topic overrides (`joint_states_topic`, etc. via ROS parameters);
it calls `/safety/trigger_estop` (`TriggerEstop`) with configurable retry interval
`0.10 s` when any immediate/sustained condition requires e-stop. It never
publishes `/safety/status`, never writes actuator controls, and never generates
motion. Thresholds and grace/timing defaults are documented in
[ARCHITECTURE.md](ARCHITECTURE.md) and `config/safety.yaml`.

### Implemented perception interfaces

`perception_node` (`embodied_perception`) exposes `/perception/detect`
(`DetectObjects`) and `/perception/debug_image` (`sensor_msgs/Image`, `rgb8`,
reliable volatile depth 1, published only when requested or when
`debug_image_enabled=true`; no continuous inference stream).

- **Observation selection and freshness:** `observation_id` of the form
  `obs-g<reset_generation>-t<stamp_ns>` selects an exact synchronized RGB-D
  bundle from the bounded observation buffer; empty selects the latest eligible
  committed bundle. Missing observations return `STALE_OBSERVATION` with
  `failure_code=MISSING_OBSERVATION` or `RESET_INVALIDATED`; observations older
  than the configured simulation/wall freshness limits return
  `STALE_OBSERVATION`; a reset generation change during inference discards the
  late result with `RESET_INVALIDATED`. Results report
  `source_observation_id`, `reset_generation`, observation age, and
  `scene_freshness` (`CURRENT`/`AGED`/`RESET_INVALIDATED`).
- **Modes and queries:** `INVENTORY` uses the configured generic vocabulary
  when `queries` is empty or explicit inventory terms; `TARGETED` requires
  non-empty referring phrases (max 128 queries, token/chars limits). Queries
  are normalized, canonicalized, deduplicated, and batched for Grounding DINO;
  unsupported phrases produce no invented detections. `marked region` queries
  use the explicitly labeled classical HSV region backend.
- **Concurrency/cancellation/timeout:** one inference request may be active;
  concurrent goals are rejected with `PERCEPTION_BUSY`. ROS goal cancellation
  returns `CANCELLED`; cooperative worker cancellation is bounded by a terminate/
  restart grace, and late results are suppressed. Per-request timeout returns
  `TIMEOUT` with `INFERENCE_TIMEOUT`, terminates an unresponsive worker, and
  discards late results. Worker startup/model-load/crash failures return
  structured codes (`MODEL_UNAVAILABLE`, `MODEL_LOAD_FAILED`,
  `WORKER_STARTUP_FAILED`, `WORKER_CRASHED`, etc.) and recover on later requests.
- **Result semantics:** detections carry category, matched query, confidence,
  pixel bbox, box area, RLE instance mask, mask quality/area, deterministic
  color classification, flags, ambiguity metadata, source backend, and source
  observation id. `metadata_json` contains stage timings, model revisions,
  device/profile, observation ages, pipeline/filter/suppression statistics,
  worker diagnostics, and debug-image publication metadata. No executable
  commands, actuator commands, or privileged simulator data are returned.
- **Resource profiles:** `cpu_only` is verified; `gpu_split`/`gpu_full` are
  defined but unverified and rejected with `UNVERIFIED_RESOURCE_PROFILE`.
- **Launch:** `perception.launch.py` accepts `scenario`, `seed`, `headless`,
  `viewer`, `eval_mode` (default `false`), `rtf`, `camera_rate`,
  `camera_width`, `camera_height`, `config_dir`, `perception_config`,
  `model_root`, `resource_profile` (default `cpu_only`), `debug_image`,
  `perception_timeout`, `include_motion`, and `rviz`. With `eval_mode=false`
  the privileged `/sim_eval/get_ground_truth` service is absent.

### Implemented scene-understanding interfaces

`scene_node` (`embodied_scene`) runs as a separate process and exposes:

| Interface | Type | QoS / semantics |
| --- | --- | --- |
| `/scene/update` | `embodied_interfaces/action/UpdateScene` | Event-driven action; one active update at a time (concurrent request returns `SCENE_BUSY`). Captures a synchronized RGB-D observation, requests `/perception/detect` for that exact `observation_id`, runs the ROS-independent scene pipeline, updates tracking, publishes the graph/markers, and returns typed graph, full JSON, compact planner view, collision payload, and metadata. Cancellation/timeout return structured statuses; perception/observation failures map to structured `failure_code` values (for example `MISSING_OBSERVATION`, `PERCEPTION_TIMEOUT`, `RESET_INVALIDATED`, `JOINT_STATE_UNAVAILABLE`, `CAMERA_MOVED`, `ROBOT_MOVED_DURING_INFERENCE`). |
| `/scene/graph` | `embodied_interfaces/msg/SceneGraph` | Reliable, transient-local, depth 1; latest graph including metadata JSON fields; reset invalidation publishes a graph with `scene_freshness=RESET_INVALIDATED`, `planning_usable=false`, and the new generation. |
| `/scene/get_graph` | `embodied_interfaces/srv/GetSceneGraph` | Synchronous query of the latest graph, optional `require_planning_usable=true`; returns typed graph + JSON, freshness/version/generation, and planning usability. |
| `/scene/markers` | `visualization_msgs/msg/MarkerArray` | Reliable, volatile; colored 3D boxes for semantic objects, unknown obstacles, and visual regions with text labels, plus line markers for asserted/uncertain spatial relations (bounded counts); reset publishes `DELETEALL`. |
| `/scene/diagnostics` | `diagnostic_msgs/msg/DiagnosticArray` | Reliable; status `scene_node` with `scene_version`, `reset_generation`, `planning_usable`, `scene_freshness`, `processing_status`, `scene_quality`, counts, failure code, stage timings, last update latency, observation ages, transform provenance, tracker/TF stats, active update id, and process RSS when available. |

**Freshness policy and planning usability:** `CURRENT` applies within 5 s
simulation/wall age. CPU-only perception inference can exceed that window while
the arm is held; if reset generation, robot joint positions
(`max_robot_joint_drift_rad` = 0.02 rad) and camera transform drift
(translation ≤ 0.01 m, rotation ≤ 0.01 rad) stayed unchanged during inference,
the graph is labeled `STABLE_AGED` and remains planning-usable up to configured
planning-age limits (600 s simulation / 900 s wall), with explicit warnings that
unattended object motion cannot be excluded from a single view. Reset generation
changes, robot/camera motion, stale observations, or missing TF/joint samples
make the graph non-planning-usable with structured failure codes.

**Collision payload:** `UpdateScene.collision_scene_json` contains the
`embodied_scene_collision_scene_v1` schema with `scene_id`, `scene_version`,
`reset_generation`, `observation_id`, `scene_freshness`, `source_mode`,
`replace=true`, and typed `objects[]` compatible with `/motion/update_planning_scene`
(`perception_estimate` provenance, padding/uncertainty, container decomposition
metadata, and unknown-obstacle conservative OBB metadata). The motion service
rejects payloads marked `source_mode="offline_artifact_replay"`. Planning
requests continue to enforce `expected_scene_version` and return
`SCENE_CHANGED` when the planning-scene version changes.

**Launch:** `scene.launch.py` launches `sim_node`, `perception_node`,
`scene_node`, and optionally `safety_monitor_node`/`motion_service_node`
(`include_motion`, `include_scene`, `rviz`). Arguments: `scenario`, `seed`,
`headless`, `viewer`, `eval_mode` (default `false`), `rtf`, `camera_rate`,
`camera_width`, `camera_height`, `config_dir`, `perception_config`,
`scene_config`, `model_root`, `resource_profile`, `debug_image`,
`perception_timeout`, `scene_timeout`, `observation_wait_timeout`,
`include_motion`, `include_scene`, and `rviz`. With `eval_mode=false` the
privileged `/sim_eval/get_ground_truth` service is absent.

### Implemented manipulation-skill interfaces

`skill_server_node` (`embodied_skills`) runs as a separate process and exposes
`/skills/execute` (`ExecuteSkill`). Manipulation skills are ROS-independent
core algorithms over a thin ROS action/transport wrapper. Full object selection
resolves scene-graph object IDs; simulator scenario object names are never
accepted as selectors. The deterministic catalog (`config/skill_catalog.yaml`)
is generated from the implemented skill registry by
`scripts/export_skill_catalog.py` and validated by `--check`.

- **Catalog:** `reach`, `grasp`, `pick`, `place`, `push`, `stack`, `release`,
  `retreat`, `move_to_perception_pose`, and `move_home`. Each skill declares
  parameter schema, preconditions, abstract effects, and typed outcomes.
- **Execution semantics:** one active skill at a time (concurrent goals return
  `BUSY`). Requests validate parameters and the scene session before execution,
  synchronize an isolated motion-planning scene from the observed graph, and
  execute real trajectories/gripper commands through the public motion,
  trajectory, and gripper interfaces. No live-scene weld/attachment is created;
  carried-object attachment exists only in the isolated planning scene and in
  holding-state bookkeeping. Pick/place/push verification uses fresh targeted
  observations when enabled.
- **Feedback/result:** feedback reports `phase`, `progress`, `target_object_id`,
  `status`, and `failure_information`. Results report typed `outcome`,
  `holding_state_json` (`EMPTY`, `CANDIDATE`, `PROVISIONALLY_HELD`,
  `VERIFIED_HELD`, `UNCERTAIN`, `RELEASED`, `LOST`), declared/verified
  `effects_json`, scene version/reset generation, stage timings, optional JSONL
  trace, and the final observation ID.
- **Outcome codes:** `SUCCESS`, `NO_GRASP_FEASIBLE`, `GRASP_NO_CONTACT`,
  `GRASP_SLIP`, `MOTION_PLAN_FAILED`, `UNREACHABLE`, `COLLISION_EVENT`,
  `OBJECT_NOT_FOUND`, `OBJECT_MOVED`, `STALE_SCENE`, `PLACE_UNSTABLE`,
  `TIMEOUT`, `CANCELLED`, `ESTOPPED`, plus structured codes such as
  `INVALID_PARAMETERS`, `UNKNOWN_SKILL`, `BUSY`, `INVALID_STATE`,
  `SCENE_CHANGED`, `SCENE_NOT_USABLE`, `RESET_INVALIDATED`,
  `VERIFICATION_INCONCLUSIVE`, and `SAFETY_NOT_NOMINAL`.
- **Launch:** `skills.launch.py` starts `sim_node`, `safety_monitor_node`,
  `motion_service_node`, `perception_node`, `scene_node`, and
  `skill_server_node`. Arguments: `scenario`, `seed`, `headless`, `viewer`,
  `eval_mode` (default `false`), `rtf`, `camera_rate`, `camera_width`,
  `camera_height`, `config_dir`, `perception_config`, `scene_config`,
  `skills_config`, `model_root`, `resource_profile`, `debug_image`,
  `perception_timeout`, `scene_timeout`, `observation_wait_timeout`,
  `enable_trace`, and `rviz`. With `eval_mode=false` the privileged
  `/sim_eval/get_ground_truth` service is absent.


### Implemented local symbolic-planning interfaces

`task_planner_node` (`embodied_task_planning`) runs as a separate process and
exposes `/planner/plan_task` (`PlanTask`). The node converts a structured scene
graph and natural-language instruction into a deterministic grounding context,
schema-constrained local Ollama symbolic generation, deterministic validation
and bounded repair with no execution or motion clients.

- **Action modes:** `PLAN` generates and validates a new symbolic plan;
  `REPAIR` validates a supplied `previous_plan_json` and requests bounded
  repair only when needed; `EXTRACT_QUERIES` returns schema-validated referring
  expressions and targeted perception queries without executable steps.
- **Result semantics:** `result_json` is always the validated structured
  result. `plan_json` is populated only when `outcome == "PLAN"` and success is
  true. `queries_json` carries targeted perception queries;
  `clarification_json` carries deterministic ambiguity metadata/questions;
  `validation_report_json` carries deterministic schema/semantic checks and
  errors; `model_id` records the model tag and digest; `timing_json` records
  node/generation/repair/validation latency; `trace_id` identifies the
  preserved trace/attempt record. Raw model outputs never include executable
  code, shell commands, actuator commands, joint trajectories, or raw poses.
- **Outcomes and error codes:** outcomes are `PLAN`, `NEEDS_CLARIFICATION`,
  `PERCEPTION_NEEDED`, `INFEASIBLE`, `PLANNING_FAILED`, `CANCELLED`, or `ERROR`
  (concurrent `BUSY` rejection). Operational error codes include
  `OLLAMA_UNAVAILABLE`, `MODEL_UNAVAILABLE`, `MODEL_DIGEST_MISMATCH`,
  `REQUEST_TIMEOUT`, `CANCELLED`, `BUSY`, `STALE_SCENE`,
  `SCENE_NOT_USABLE`, `SCENE_NOT_LIVE`, `SCENE_REFERENCE_MISMATCH`,
  `SCENE_CHANGED`, `SCENE_SERVICE_UNAVAILABLE`, `SCENE_SERVICE_TIMEOUT`,
  `INVALID_SCENE_GRAPH`, `INVALID_MODE`, `INVALID_REQUEST`,
  `HOLDING_STATE_INVALID`, and `MODEL_PLANNING_FAILED`.
- **Scene input and freshness:** requests may carry `scene_graph_json`
  directly or leave it empty with `scene_reference="latest"` to fetch the
  latest graph from `GetSceneGraph`. The node subscribes to `/scene/graph`
  (reliable transient-local) to track the newest published scene identity,
  version, reset generation, freshness, and planning usability. It rejects
  stale/unusable scenes, mismatched expected versions/reset generations,
  recorded-scene input when `reject_recorded_scene` is enabled, and returns
  `SCENE_CHANGED` if the published scene changes while inference is active so
  a late plan is never accepted.
- **Concurrency, cancellation, and deadlines:** one active request is allowed;
  concurrent goals immediately return `BUSY`. Cancellation sets the worker
  cancel event, aborts the in-flight local HTTP socket, discards late output,
  returns `CANCELLED` (with canceled action status), and leaves the node
  responsive. Request timeouts are bounded by node/LLM limits and return
  `REQUEST_TIMEOUT` without accepting late output. `EXTRACT_QUERIES` and
  `PLAN` progress feedback reports phases such as `RESOLVING_OBJECTS`,
  `GENERATING_PLAN`, `VALIDATING_PLAN`, `REPAIRING_PLAN`, `COMPLETED`,
  `CANCELLED`, and `FAILED`.
- **Boundary:** the node consumes scene graphs and local Ollama only; it has no
  `/skills/execute`, motion, actuator, `/sim_eval`, or `/eval/` clients, no
  shell/dynamic-code paths, and never emits executable robot commands.
- **Launch:** `planning.launch.py` launches `task_planner_node` with arguments
  `config_dir`, `planning_config`, `action_name`, `scene_graph_topic`,
  `get_graph_service`, `ollama_endpoint`, `model`, `expected_digest`,
  `timeout_s`, `num_thread`, `keep_alive`, `reject_recorded_scene`, and
  `trace_enabled`. Defaults come from `config/planning.yaml` (local loopback
  Ollama endpoint, selected model digest, and prompt/catalog hashes).

### Implemented behavior-tree executive interfaces

- **`executive_node` (`embodied_executive`):** thin ROS 2 wrapper over the
  ROS-independent py_trees executive core.
  - Action `/executive/execute_instruction` (`ExecuteInstruction`): one active
    instruction at a time; conflicting concurrent goals receive a structured
    `FAILED`/`BUSY` result. Validates instruction length, strict options,
    resource profile (`cpu_only` verified), and fresh `NOMINAL` simulator and
    independent-monitor safety states before starting. Feedback reports
    stage/state/tree status/current skill/step/recovery/progress/failure.
    Results carry the structured status listed above, validated plan metadata,
    step records, recovery summary, independent goal verification, safety
    outcome (including actual holding state and safe-termination result),
    measured timings/counters/cancellation metrics, trace id/path and error code.
  - Service `/bt/snapshot` (`GetBehaviorTreeSnapshot`): active/latest
    behavior-tree text and JSON snapshots plus public bounded context summary.
  - Topic `/executive/status` (`TaskStatus`): `IDLE`/`RUNNING`/`RECOVERING`/
    `SUCCEEDED`/`FAILED`/`CANCELED` progress status with task id/current skill/
    progress/message.
  - Consumes `/planner/plan_task`, `/scene/update`, `/scene/graph`,
    `/scene/get_graph`, `/skills/execute`, `/skills/get_state`,
    `/safety/status`, `/safety/monitor_status`, `/diagnostics`; no actuator,
    motion, simulator, or `/sim_eval` clients.
  - Configuration `config/executive.yaml` defines interfaces, scene freshness/
    age limits, wall/simulation deadlines, budgets, ordered recovery chains,
    safe-termination authorization, verification tolerances, ablation switches
    (`recovery_enabled`, `closed_loop_verification`, reserved `validator_enabled`
    which must remain true), trace/snapshot directories and node timings.
  - Launch: `ros2 launch embodied_bringup executive.launch.py` launches only
    `executive_node`; combine with the simulation/perception/scene/motion/
    skills and planning launch files for a complete system. Launch arguments
    override config/action/topic/service names, tick/status periods, and trace
    enablement.
- **Skill state query:** `skill_server_node` also serves `/skills/get_state`
  (`GetSkillState`) with read-only holding state, scene version, reset
  generation, busy/active skill flags for executive reconciliation.
- **Evaluation-only fault injection boundary:** `embodied_eval.fault_injection`
  provides evaluator-side transport proxies for temporary `DetectObjects`
  failures, corrupted `PlanTask` responses (malformed JSON/unsupported
  action/unknown object while preserving outer success claims), stale/obstacle-
  mutated `GetSceneGraph` responses, and a client for the eval_mode-gated
  `/sim_eval/inject_fault` simulator service. Injection metadata is recorded
  separately in evaluator JSONL files; the executive infers failures only from
  ordinary action results/observations. Autonomous packages never import
  `embodied_eval`.

### `motion.launch.py`

`ros2 launch embodied_bringup motion.launch.py` launches `sim_node`,
`safety_monitor_node`, and `motion_service_node` with arguments:
`scenario`, `seed`, `headless`, `viewer`, `eval_mode` (default `false`),
`rtf`, `camera_rate`, `camera_width`, `camera_height`, `config_dir`,
`motion_config`, `safety_config`, and `rviz`. `sim.launch.py` preserves its
existing arguments and adds `config_dir` for explicit configuration roots.
`eval_mode=false` ensures `/sim_eval/get_ground_truth` is absent.

### Evaluation tooling and planned ROS nodes

The independent evaluator, versioned benchmark manifest validator, resumable
bounded runner, qualification wrapper and outcome/metric aggregation are
implemented as ROS-independent libraries and bounded CLI tooling under
`embodied_eval` and `scripts/validation/`; a dedicated ROS `eval_node` is not
implemented. Scene graphs and perception-derived object geometry are implemented
in `scene_node` and must never be populated from privileged simulator ground
truth in autonomous paths. The evaluation-only simulator fault service is
documented above and exists only when `eval_mode=true`; it is never used by
autonomous decision-making. Evaluation-only ground truth/fault clients are used
only by explicit evaluator tooling, never by autonomous packages.

## 4. Coordinate and sensor conventions

- **Spatial language (D9):** robot-base frame `panda_link0`; `+x` forward/away
  from robot, `+y` left, `+z` up; left/right = `±y`; "in front of" = closer to
  the robot; "behind" = farther. Stored in `config/robot.yaml`.
- **RGB-D (D10):** `32FC1` meters z-depth aligned with RGB; invalid/background
  `0.0`; intrinsics/extrinsics documented in Section 2; pixel-center convention
  `cx=(W-1)/2`, `cy=(H-1)/2`; optical frame `camera_color_optical_frame`
  (`+z` forward, `+x` right, `+y` down). Camera body frame `camera_link` follows
  REP-103 (`+x` forward, `+y` left, `+z` up) with fixed rotation to optical
  frame quaternion `(-0.5, 0.5, -0.5, 0.5)` (x, y, z, w).
- **Gripper width:** total finger displacement `[0, 0.08] m`; inner pad gap =
  width + `0.003 m`.
- **TCP / motion frames:** IK and Cartesian targets are TCP poses
  (`panda_hand_tcp`, offset `[0, 0, 0.1034] m` in `panda_hand`) expressed in
  `world`, `panda_link0` (robot-base REP-103 convention; `+x` forward,
  `+y` left, `+z` up), or alias `robot_base`. Planning results reference the
  same static table geometry as the simulation and explicitly supplied
  collision objects in supported frames; no movable-object TF frames are used.
- **Scene frames:** scene graph poses/geometry are expressed in `world`
  (`frame_id`); D9 spatial relations are computed in `panda_link0`
  (robot-base frame, +x forward/away, +y left, +z up; "in front of" = closer to
  robot). Unknown obstacles and partial/occluded geometry carry explicit
  uncertainty and conservative collision padding; no movable-object TF frames
  are published.
- **Inference outputs:** JSON schema-validated by Pydantic; no executable code,
  shell commands, raw actuator commands, or joint trajectories from the LLM.

## 7. Unified system bringup, CLI and benchmark tooling interfaces

### `embodied_bringup` launch and readiness topics

`ros2 launch embodied_bringup system.launch.py` exposes launch arguments:
`scenario` (default `basic_pick_place`), `seed` (default `1001`), `headless`
(default `true`), `viewer` (default `false`), `eval_mode` (default `false`),
`rtf` (`1.0`), `camera_rate` (`0.25`), `camera_width` (`640`),
`camera_height` (`480`), `config_dir` (installed package share config by
default), `model_root` (empty resolves via `EMBODIED_MODEL_DIR`/config),
`resource_profile` (`cpu_only`), `planner_model` (`qwen2.5:1.5b-instruct`),
`planner_expected_digest` (empty uses committed digest),
`planner_timeout_s` (`300.0`), `planner_keep_alive` (`0s` duration string for
immediate model unload), `planner_num_thread` (`-1`), `perception_timeout`
(`420.0`), `scene_timeout` (`420.0`), `observation_wait_timeout` (`60.0`),
`action_result_timeout_margin_s` (`10.0`), `enable_trace` (`true`),
`executive_tick_period_s` (`0.02`), `held_grasp_visual_verification` (`config`
meaning committed config value `false`), `auxiliary_nice` (`10`),
`auxiliary_cpus` (auto-derived remaining CPUs on hosts with ≥8 logical CPUs
when `taskset` is available; empty disables pinning), `safety_core_placement`
(`auto` reserves the lowest allowed CPU for simulator physics/state and the
independent monitor with rendering on the other CPUs; an explicit logical CPU
value or `disabled` is also accepted), `readiness_timeout_s` (`120.0`),
`readiness_settle_s` (`1.5`), optional interface-name overrides
`planner_node_action_name`/`scene_detect_action`/`scene_get_graph_service`
(empty uses configured defaults), and `rviz` (default `false`). Existing
`sim.launch.py`, `motion.launch.py`, `perception.launch.py`,
`scene.launch.py`, `skills.launch.py`, `planning.launch.py` and
`executive.launch.py` remain compatible and unchanged in interface.

`system_readiness_probe` (node `system_readiness_node`) publishes
standard `std_msgs` topics only:

| Topic | Type | QoS | Payload |
| --- | --- | --- | --- |
| `/system/ready` | `std_msgs/msg/Bool` | Reliable, transient-local, depth 1 | `true` after all required action servers/services are ready, safety/monitor status fresh and nominal (monitor may be `WARNING`), joint states are received, and the settle interval elapsed; returns `false` if a required interface/stream degrades |
| `/system/readiness_status` | `std_msgs/msg/String` | Reliable, transient-local, depth 1 | JSON check breakdown: action/service readiness maps, missing interfaces/blocking reasons, safety/monitor states and messages/active faults, safety-latch flag, failure-category hint, joint-state count, elapsed/readiness timeout and evaluation-boundary note |

### Instruction CLI exit codes (`scripts/instruction_cli.py`)

The CLI is a public-interface client only: it waits for required upstream
actions/services and safety streams (readiness timeout default 120 s), submits
one `ExecuteInstruction` goal, and prints structured result fields including
status, error code, message, clarification, plan/step counts, recovery attempts,
goal verification, final safety, wall time and trace ID/path. It supports
positional instruction or `--instruction`, optional `--instruction-id` (generated
when omitted), `--timeout` (default/max 1500 s, bounded by executive config),
`--readiness-timeout`, `--json`, `--save-result PATH`, `--quiet`; SIGINT/SIGTERM
requests goal cancellation and waits boundedly for the structured result. No
flags expose validator/recovery/safety/collision disabling or arbitrary
execution-option JSON; the goal sends `execution_options_json=""` and
`resource_profile=""` so committed configuration defaults apply.

| Exit code | Meaning |
| --- | --- |
| 0 | `SUCCESS` |
| 2 | `NEEDS_CLARIFICATION` |
| 3 | `INFEASIBLE` |
| 4 | `PERCEPTION_NEEDED` |
| 5 | `FAILED` |
| 6 | `TIMEOUT` |
| 7 | `CANCELLED` |
| 8 | `ESTOPPED` |
| 9 | `SCENE_CHANGED` |
| 10 | readiness/connection/internal CLI error or unknown status |
| 64 | command-line usage error |

### Benchmark manifests, runner and evaluator

`benchmarks/manifests/*.json` are validated by
`embodied_eval.benchmark_manifest` and `scripts/validation/benchmark_manifests.py`
(JSON schema version 2; deterministic canonical SHA-256 `manifest_hash`;
hash-bound software/config maps; episode identifier/suite/profile/family/split/
seed/scenario/configuration/instruction-or-target/experimental conditions/
evaluation criteria/deadline/retry policy/artifact location/case kind). The
qualification manifest requires `eval_mode=false` and
`independent_evaluation_mode=public_scene_graph_fresh_observation`; validation
rejects qualification configurations that request privileged ground truth on
the autonomous path. Held-out seeds `9001`–`9100` remain reserved and rejected
in development execution mode; Standard (`9001`–`9050`) is a nested subset of
Extended (`9001`–`9100`).

The runner CLI `scripts/validation/system_benchmark_runner.py` exposes `list`,
`summary`, `preflight` (`--canary-s`) and `run` with `--manifest`, `--run-root`,
`--execution-mode`, `--profile`, `--suite`, `--family`, `--episode-id`,
`--max-episodes`/`--batch-size` (1–3, default 1), `--dry-run`,
`--list-pending`, `--resume`/`--no-resume`, `--retry-failed`, `--force`
(explicit requalification of incompatible prior records while preserving older
attempts), `--skip-live-hash-check`, `--ros-domain-id`, `--startup-timeout-s`,
`--qualification-mode`, `--auxiliary-cpus`, `--safety-core-placement`,
`--ollama-cpus`, `--ollama-nice`, `--preflight-canary-s` and
`--allow-startup-operator-reset` (qualification mode only: at most one explicit
operator safety reset during startup readiness before instruction submission
after a verified host-pause monitor latch, with recorded idle/stationary
preconditions and never during active motion). It writes JSON attempt records
under `<run-root>/attempts/<episode_id>__attempt_NN.json`, latest case copies
under `<run-root>/cases/<episode_id>.json`, unique per-attempt run directories
`<run-root>/attempt_runs/<episode_id>/attempt_NN_<timestamp>_<suffix>/` and
`summary.json`. Attempt records include host preflight checks, committed
`config/benchmark_runtime.yaml` tuning and thread environment, actual
process-tree affinity/nice/thread audit, per-CPU utilization, `/clock`,
`/joint_states` and `/tf` arrival-gap evidence, scheduler-gap monitor evidence,
readiness history, `cli_invoked` vs confirmed `instruction_submitted` status,
fault-probe invocation guard evidence and categorized failure
(`HOST_SCHEDULING_STALL`, `SAFETY_LATCHED`, `READINESS_TIMEOUT`, `STARTUP_RACE`,
`CODE_FAILURE`, `FAULT_PROBE_NOT_INVOKED`, `OTHER`). Aggregated summaries
include explicit end-to-end `error` ratios, structured primary host-pause
failure counts (`host_pause_failed_episodes`), independent outcome categories
(`task_success`, `clarification_or_rejection`, `fault_handling_success`,
`infrastructure_interruption`, `invalid_benchmark_case`, `task_failure`) with
separate first-attempt/retry category counts and denominators excluding
infrastructure/invalid cases, and fault-injection counts based on actual
recorded/evaluator metadata rather than empty placeholder lists.

`scripts/benchmark_runner_supervised.py` is the signal-safe outer-supervision
entry point for bounded live runner invocations: it runs the unchanged runner
in a separate session, intercepts outer SIGINT/SIGTERM/SIGHUP, cancels the
active instruction CLI gracefully with SIGINT, applies bounded
SIGINT→SIGTERM→SIGKILL escalation when required, stops launch/proxy process
groups for startup/no-CLI phases or at the overall bound, preserves partial
attempt directories/logs/trace/snapshot references, writes
`supervisor_events.jsonl` and per-attempt interruption sidecars, and classifies
interrupted attempts as `infrastructure_interruption` without changing safety
or protocol behavior. `scripts/validation/benchmark_protocol_validation.py`
performs static pre-execution protocol/scenario validation without launching
the stack or modifying manifests: it checks scenario/seed generation, selector/object/
protected-object/destination/region existence and uniqueness, instruction
parser support and attribute/color/relation consistency, criteria/instruction
family alignment, pre-satisfied initial goals, expected-status/classification
consistency, required evaluation-mode metadata, fault-probe triggerability and
invocation rules, and documented cross-profile seed overlaps. Corrected Smoke
v2 manifests are validated during build/freeze/verify; the executed and
refrozen Smoke v1 manifests remain archived with an exact field-level diff
artifact.

`embodied_eval.system_metrics` supports evaluator-only `GetGroundTruth`
snapshots in explicit `eval_mode=true` and a `public_scene_graph_fresh_observation`
mode for `eval_mode=false` using a fresh post-instruction public scene graph
(or evaluator-requested public `/scene/update` fallback) with geometry and
`inside` relation checks; records explicitly mark `evidence_source` and
`privileged_ground_truth_used` so evidence modes are never conflated. Aggregate
records include explicit denominators, separate first-attempt/retry/final
accounting, explicit operator-reset records and evaluation-only fault-injection
metadata. `scripts/validation/system_qualification.py` adds `preflight`,
`startup-audit`, `run-qualification` and `summarize` helpers. These tools are
separate from normal runtime launch and never run inside autonomous nodes.
