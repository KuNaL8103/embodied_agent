# ROS 2 Interfaces — embodied_agent

**Status:** `embodied_sim` exposes the implemented simulation interfaces
described in this document. Custom `embodied_interfaces` messages/services/
actions remain provisional v0 definitions. Functional perception, scene,
motion, skills, planner, executive, and full evaluation nodes are not yet
implemented; their rows are marked planned.

## 1. Implemented custom interfaces (`embodied_interfaces`)

Build type: `ament_cmake` + `rosidl_default_generators`; verified by `colcon
build` and `colcon test`.

### Messages

| Message | Fields (explicit units/frames/status) |
| --- | --- |
| `SafetyStatus.msg` | `builtin_interfaces/Time stamp`, `string state` (`NOMINAL`, `DEGRADED`, `ESTOP`, `FAULT`), `bool estop_engaged`, `string[] active_faults`, `string message` |
| `TaskStatus.msg` | `stamp`, `string task_id`, `string state` (`IDLE`, `RUNNING`, `SUCCEEDED`, `FAILED`, `CANCELED`, `RECOVERING`), `string current_skill`, `float32 progress` in `[0,1]`, `string message` |
| `ObjectDetection.msg` | `string detection_id`, `string label`, `float32 confidence` in `[0,1]`, `float32[4] bbox_xyxy` in source-image pixels `[x_min,y_min,x_max,y_max]`, `float32 mask_area_fraction` |
| `ObjectNode.msg` | `string object_id`, `string label`, `geometry_msgs/Pose pose` in `SceneGraph.header.frame_id`, `geometry_msgs/Vector3 size` in meters, `string frame_id`, `float32 confidence`, `bool tracked`, `Time last_seen` |
| `SpatialRelation.msg` | `string subject_id`, `string predicate` (e.g. `left_of`, `right_of`, `in_front_of`, `behind`, `inside`, `on`), `string object_id`, `float32 confidence` |
| `SceneGraph.msg` | `std_msgs/Header header`, `string scene_id`, `ObjectNode[] objects`, `SpatialRelation[] relations` |

### Actions

| Action | Goal | Result | Feedback |
| --- | --- | --- | --- |
| `DetectObjects` | `mode` (`INVENTORY`/`TARGETED`), `queries[]`, `instruction`, `return_debug_image` | `success`, `stamp`, `frame_id`, `ObjectDetection[] detections`, `error_message` | `phase`, `progress` |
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
| `SolveIK` | `target_pose`, `seed_joint_positions[]`, `frame_id` | `success`, `joint_positions[]`, `position_error_m`, `orientation_error_rad`, `message` | Planned motion debug/test wrapper |
| `PlanJointPath` | `start_joint_positions[]`, `goal_joint_positions[]`, `timeout_sec` | `success`, `trajectory_msgs/JointTrajectory trajectory`, `message` | Planned collision-aware planning |
| `UpdatePlanningScene` | `scene_graph_json`, `remove_missing` | `success`, `message` | Planned isolated planning scene only (D4) |
| `GetSceneGraph` | `request_id` | `available`, `SceneGraph graph`, `message` | Planned scene query |
| `GetGroundTruth` | `object_ids[]` | `success`, `object_ids[]`, `labels[]`, `geometry_msgs/Pose[] poses`, `message` | Implemented on `sim_node` **only when `eval_mode=true`**; absent by default; privileged evaluation only |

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
- **Supported interpolation:** zero-velocity cubic smoothstep between consecutive
  waypoints (with an implicit segment from current state to the first point when
  its time > 0). Peak segment velocity `1.5·|Δq|/T` and acceleration
  `6·|Δq|/T²` are validated against physical Franka limits
  `[2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61] rad/s` and
  `[15.0, 7.5, 10.0, 12.5, 15.0, 20.0, 20.0] rad/s²`; violations return
  `INVALID_GOAL`. Trajectory duration must not exceed 30 s. Component
  tolerances and point velocity/acceleration fields are not supported (component
  tolerances rejected; position fields are used).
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
  time, reset generation, model version, eval mode.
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

## 3. Planned computation graph

Planned nodes: `safety_monitor_node` (`embodied_motion`),
`perception_node` (`embodied_perception`), `scene_node` (`embodied_scene`),
`motion_service_node` (`embodied_motion`), `skill_server_node`
(`embodied_skills`), `task_planner_node` (`embodied_task_planning`),
`executive_node` (`embodied_executive`), `eval_node` (`embodied_eval`).

Planned topics/actions/services not listed in Section 2 include `/scene/graph`,
`/scene/markers`, `/scene/get_graph`, `/scene/update`, `/perception/detect`,
`/perception/debug_image`, `/motion/solve_ik`, `/motion/plan_joint_path`,
`/motion/update_planning_scene`, `/skills/execute`, `/planner/plan_task`,
`/executive/execute_instruction`, `/executive/status`, and `/bt/snapshot`.
Scene-graph objects and perception-derived object frames belong to later
implementation; they must never be populated from privileged simulator ground
truth in autonomous paths.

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
- **Inference outputs:** JSON schema-validated by Pydantic; no executable code,
  shell commands, raw actuator commands, or joint trajectories from the LLM.
