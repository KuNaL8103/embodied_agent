# ROS 2 Interfaces — embodied_agent

**Status:** `embodied_sim`, `embodied_motion`, and `embodied_perception` expose
the implemented simulation, motion, and open-vocabulary perception interfaces
described in this document. Custom `embodied_interfaces` messages/services/
actions remain provisional v0 definitions. Scene understanding, manipulation
skills, LLM planning, behavior-tree executive, and full evaluation nodes are not
yet implemented; their rows are marked planned. Motion services require explicit
collision-object inputs and do not query privileged simulator state. Perception
uses camera-derived observations only and contains no privileged-service
clients.

## 1. Implemented custom interfaces (`embodied_interfaces`)

Build type: `ament_cmake` + `rosidl_default_generators`; verified by `colcon
build` and `colcon test`.

### Messages

| Message | Fields (explicit units/frames/status) |
| --- | --- |
| `SafetyStatus.msg` | `builtin_interfaces/Time stamp`, `string state` (`NOMINAL`, `DEGRADED`, `ESTOP`, `FAULT`), `bool estop_engaged`, `string[] active_faults`, `string message` |
| `TaskStatus.msg` | `stamp`, `string task_id`, `string state` (`IDLE`, `RUNNING`, `SUCCEEDED`, `FAILED`, `CANCELED`, `RECOVERING`), `string current_skill`, `float32 progress` in `[0,1]`, `string message` |
| `ObjectDetection.msg` | `detection_id`, `label` (canonical category), `matched_query`, `model_text_label`, `confidence` in `[0,1]`, `bbox_xyxy[4]` in source-image pixels `[x_min,y_min,x_max,y_max]`, `bbox_area_px`, `mask_valid`, `mask_width`, `mask_height`, `mask_rle_counts[]` (row-major background-first RLE), `mask_area_px`, `mask_area_fraction`, `mask_quality`, `color`, `color_confidence`, `color_unknown`, `color_ambiguous`, `flags[]`, `border_truncated`, `ambiguous`, `ambiguity_reason`, `ambiguity_candidate_ids[]`, `ambiguity_candidate_scores[]`, `source` (`grounding_dino`, `grounding_dino_box_only`, or `classical_region`), `source_observation_id`, `segmentation_failure` |
| `ObjectNode.msg` | `string object_id`, `string label`, `geometry_msgs/Pose pose` in `SceneGraph.header.frame_id`, `geometry_msgs/Vector3 size` in meters, `string frame_id`, `float32 confidence`, `bool tracked`, `Time last_seen` |
| `SpatialRelation.msg` | `string subject_id`, `string predicate` (e.g. `left_of`, `right_of`, `in_front_of`, `behind`, `inside`, `on`), `string object_id`, `float32 confidence` |
| `SceneGraph.msg` | `std_msgs/Header header`, `string scene_id`, `ObjectNode[] objects`, `SpatialRelation[] relations` |

### Actions

| Action | Goal | Result | Feedback |
| --- | --- | --- | --- |
| `DetectObjects` | `mode` (`INVENTORY`/`TARGETED`), `queries[]`, `instruction`, `return_debug_image`, `observation_id` (empty selects latest eligible committed bundle), `timeout_sec` (0 uses configured default), `box_threshold_override`, `text_threshold_override`, `resource_profile` | `success`, `completion_status` (`SUCCESS`/`EMPTY`/`PARTIAL`/`FAILED`/`TIMEOUT`/`CANCELLED`/`STALE_OBSERVATION`), `stamp`, `frame_id`, `source_observation_id`, `image_width`, `image_height`, `reset_generation`, `requested_queries[]`, `processed_queries[]`, detector/segmenter model IDs and revisions, `resource_profile`, `device`, `ObjectDetection[] detections`, `warnings[]`, `errors[]`, `failure_code`, `failure_message`, `stage_timings_json`, `ambiguity_json`, `metadata_json`, `error_message` | `phase` (`WAITING_FOR_OBSERVATION`, `LOADING_DETECTOR`, `LOADING_SEGMENTER`, `DETECTING`, `SEGMENTING`, `FILTERING`, `CLASSIFYING_COLOR`, `FINALIZING`), `progress` (reserved 0.0) |
| `UpdateScene` | `reason`, `force_refresh` | `success`, `SceneGraph graph`, `error_message` | `phase`, `progress` |
| `ExecuteSkill` | `skill_name` (catalog only), `target_object_id`, `reference_object_id`, `placement_relation`, `target_pose`, `use_target_pose` | `success`, `skill_name`, `message` | `phase`, `progress` |
| `PlanTask` | `mode` (`EXTRACT_QUERIES`/`PLAN`/`REPAIR`), `instruction`, `scene_graph_json`, `previous_plan_json`, `failure_context` | `success`, `mode`, `result_json` (schema-validated JSON; never executable code/commands), `error_message` | `phase`, `progress` |
| `ExecuteInstruction` | `instruction`, `allow_clarification_request` | `success`, `task_id`, `message`, `clarification_question` | `state`, `current_skill`, `progress` |

### Services

| Service | Request | Response | Notes |
| --- | --- | --- | --- |
| `ResetScenario` | `scenario_id`, `seed`, `enable_eval_mode` | `success`, `message` | Implemented on `sim_node`; `enable_eval_mode` must match startup `eval_mode`; message includes scenario hash, config hash, simulation time, reset generation transition, and safety state |
| `TriggerEstop` | `reason` | `success`, `message` | Implemented on `sim_node`; latches `ESTOP` |
| `ResetSafety` | `reason` | `success`, `message` | Implemented on `sim_node`; requires no active goals, low velocities, and no active contact faults |
| `SolveIK` | `target_pose`, `seed_joint_positions[]`, `frame_id`, `position_tolerance_m`, `orientation_tolerance_rad`, `max_iterations`, `timeout_sec`, `number_of_restarts` | `success`, `joint_positions[]`, `position_error_m`, `orientation_error_rad`, `message`, `failure_reason`, `solve_time_sec`, `restarts_used`, `iterations` | Implemented on `motion_service_node`; TCP pose `panda_hand_tcp` in `world`/`panda_link0`/`robot_base`; zero tolerance/timeout/iteration/restart fields use configured defaults |
| `PlanJointPath` | `start_joint_positions[]`, `goal_joint_positions[]`, `timeout_sec`, `target_pose`, `frame_id`, `use_pose_goal`, `planning_backend`, `expected_scene_version` | `success`, `trajectory_msgs/JointTrajectory trajectory`, `message`, `failure_reason`, `planning_backend`, `scene_version`, `reset_generation`, `planning_time_sec`, `timed_trajectory`, `waypoint_count`, `path_length`, `min_sampled_clearance_m`, `geometric_path[]` | Implemented on `motion_service_node`; joint or pose goal (`rrt_connect` or `direct_interpolation`), returns timed trajectory + flattened geometric path; `expected_scene_version=0` skips exact-version check |
| `UpdatePlanningScene` | `scene_graph_json`, `remove_missing` | `success`, `message`, `scene_version` | Implemented on `motion_service_node`; atomic validated update of isolated planning scene (D4) |
| `GetSceneGraph` | `request_id` | `available`, `SceneGraph graph`, `message` | Planned scene query |
| `GetGroundTruth` | `object_ids[]`, optional exact `image_stamp` + `reset_generation`, `include_instance_masks` | `success`, `object_ids[]`, `labels[]`, `geometry_msgs/Pose[] poses`, `categories[]`, `colors[]`, `visibility_groups[]`, `visible_fraction[]`, `border_truncated[]`, `mask_rle_offsets[]`, `mask_rle_counts[]`, `mask_width`, `mask_height`, `stamp`, `frame_id`, `reset_generation`, `message` | Implemented on `sim_node` **only when `eval_mode=true`**; absent by default; privileged evaluation only. Legacy `object_ids[]`-only calls preserve the original pose-list behavior; mask-capable calls render instance masks from the exact cached observation snapshot (`stamp` + `reset_generation`) and include marked-region entries |

## 2. Implemented `sim_node` interfaces

### Topics and QoS

| Topic | Type | Publisher | Rate | QoS | Notes |
| --- | --- | --- | --- | --- | --- |
| `/clock` | `rosgraph_msgs/msg/Clock` | `sim_node` | every 0.01 s sim (100 Hz sim) | Reliable, volatile, keep-last depth 10 | Monotonic across scenario resets |
| `/joint_states` | `sensor_msgs/msg/JointState` | `sim_node` | every control tick | Best-effort, volatile, depth 10 | Names: `panda_joint1..7`, `panda_finger_joint1..2`; positions/velocities; effort empty |
| `/tf` | `tf2_msgs/msg/TFMessage` | `sim_node` | every control tick | TF2 `TransformBroadcaster` default (reliable volatile depth 100) | Robot link chain, fingers, `world`→`camera_link` |
| `/tf_static` | `tf2_msgs/msg/TFMessage` | `sim_node` | once at startup | Reliable, transient-local, depth 100 | `world`→`panda_link0`, `world`→`table`, `panda_hand`→`panda_hand_tcp`, `camera_link`→`camera_color_optical_frame` |
| `/camera/color/image_raw` | `sensor_msgs/msg/Image` | `sim_node` rendering worker | configurable; default 1 Hz | Best-effort, volatile, depth 1–2 | Encoding `rgb8`; frame `camera_color_optical_frame` |
| `/camera/depth/image_raw` | `sensor_msgs/msg/Image` | `sim_node` rendering worker | same timestamp as RGB | Best-effort, volatile, depth 1–2 | Encoding `32FC1`, little-endian, meters z-depth along camera axis, aligned with RGB, frame `camera_color_optical_frame` |
| `/camera/color/camera_info` | `sensor_msgs/msg/CameraInfo` | `sim_node` rendering worker | same observation | same as RGB | Pinhole `K`/`P`, `D` zeros, `plumb_bob`, same stamp/frame as image |
| `/camera/depth/camera_info` | `sensor_msgs/msg/CameraInfo` | `sim_node` rendering worker | same observation | same as depth | Same calibration as color because depth is aligned |
| `/diagnostics` | `diagnostic_msgs/msg/DiagnosticArray` | `sim_node` | 1 Hz wall | Reliable, volatile, depth 10 | `simulation`, `simulation_timing`, `controllers`, `safety`, `rendering` statuses; no object poses/identities |
| `/safety/status` | `embodied_interfaces/msg/SafetyStatus` | `sim_node` | on change + 20 Hz sim heartbeat | Reliable, transient-local, depth 1 | Late subscribers receive latest latched state |

**Synchronization:** RGB, depth, color camera info, depth camera info, and
robot state/TF share the same simulation timestamp for each observation (TF and
`/joint_states` are published each control tick, so the transform for the image
timestamp is available). Observation age and freshness are reported in
diagnostics. Frames from earlier reset generations are dropped; reset clears
pending render requests and recreates the rendering worker. Scenario reset
preserves the simulation clock monotonically and increments `reset_generation`.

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
  `/safety/reset`.
- **`/safety/reset`** (`ResetSafety`): clears `ESTOP` and dynamic faults only if
  no active goals, arm/finger velocities are stopped, and no contact faults are
  active; otherwise returns `success=false` with diagnostics message.
- **`/sim_eval/get_ground_truth`** (`GetGroundTruth`): created only when
  `eval_mode=true`; accepts empty `object_ids` for all objects or a subset;
  returns ids, labels, body-origin poses in `world`, and simulation/generation
  metadata in `message`; unknown ids return `success=false`. The provider also
  offers geometry/velocity in its Python API for isolated evaluator/fixture use.
  Autonomous packages are statically forbidden from referencing this interface.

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
- `rendering`: camera target rate/resolution, frames published/dropped/failures,
  render queue depth/busy/pending, worker alive, RGB/depth/total latencies,
  observation age (sim/wall), achieved publish rate.

## 3. Implemented motion interfaces and planned nodes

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

### `motion.launch.py`

`ros2 launch embodied_bringup motion.launch.py` launches `sim_node`,
`safety_monitor_node`, and `motion_service_node` with arguments:
`scenario`, `seed`, `headless`, `viewer`, `eval_mode` (default `false`),
`rtf`, `camera_rate`, `camera_width`, `camera_height`, `config_dir`,
`motion_config`, `safety_config`, and `rviz`. `sim.launch.py` preserves its
existing arguments and adds `config_dir` for explicit configuration roots.
`eval_mode=false` ensures `/sim_eval/get_ground_truth` is absent.

### Planned nodes and interfaces

Planned nodes: `scene_node` (`embodied_scene`), `skill_server_node`
(`embodied_skills`), `task_planner_node` (`embodied_task_planning`),
`executive_node` (`embodied_executive`), `eval_node` (`embodied_eval`).

Planned topics/actions/services not listed above include `/scene/graph`,
`/scene/markers`, `/scene/get_graph`, `/scene/update`, `/skills/execute`,
`/planner/plan_task`, `/executive/execute_instruction`, `/executive/status`,
and `/bt/snapshot`. Scene-graph objects and perception-derived object frames
belong to later implementation; they must never be populated from privileged
simulator ground truth in autonomous paths.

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
- **Inference outputs:** JSON schema-validated by Pydantic; no executable code,
  shell commands, raw actuator commands, or joint trajectories from the LLM.
