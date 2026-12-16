# ROS 2 Interfaces — embodied_agent (v0 provisional)

**Status:** The current release defines and compiles provisional v0 custom
interfaces and documents the planned computation graph. Functional nodes are not
implemented yet. Interface definitions and rates are design targets, not
measured performance claims, and may evolve during implementation.

## 1. Implemented custom interfaces (`embodied_interfaces`)

Build type: `ament_cmake` + `rosidl_default_generators`; verified by `colcon
build` and `colcon test` (interface generation test + `ros2 interface show`).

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
| `ResetScenario` | `scenario_id`, `seed`, `enable_eval_mode` | `success`, `message` | Simulation/eval tooling only |
| `TriggerEstop` | `reason` | `success`, `message` | Safety |
| `ResetSafety` | `reason` | `success`, `message` | Safety; requires safe state |
| `SolveIK` | `target_pose`, `seed_joint_positions[]`, `frame_id` | `success`, `joint_positions[]`, `position_error_m`, `orientation_error_rad`, `message` | Motion debug/test wrapper |
| `PlanJointPath` | `start_joint_positions[]`, `goal_joint_positions[]`, `timeout_sec` | `success`, `trajectory_msgs/JointTrajectory trajectory`, `message` | Collision-aware planning |
| `UpdatePlanningScene` | `scene_graph_json`, `remove_missing` | `success`, `message` | Isolated planning scene only (D4) |
| `GetSceneGraph` | `request_id` | `available`, `SceneGraph graph`, `message` | Scene query |
| `GetGroundTruth` | `object_ids[]` | `success`, `object_ids[]`, `labels[]`, `poses[]`, `message` | **Privileged evaluation only; server must exist only in explicit `eval_mode`** |

`GetGroundTruth.srv` is declared for future evaluation tooling only. Autonomous
packages are statically forbidden from importing/referencing it (see
`tests/architecture/test_privileged_boundary.py`). Runtime service gating must
be enforced when `eval_node` is implemented in the evaluation integration.

## 2. Planned ROS 2 computation graph

### Nodes (provisional ownership)

| Node | Package | Responsibility | Current status |
| --- | --- | --- | --- |
| `sim_node` | `embodied_sim` | Single actuator owner: physics, stepping, rendering, trajectories, gripper, contacts, `/clock` | Planned |
| `safety_monitor_node` | `embodied_motion` (or designated safety component) | Limits/faults/estop, safety status | Planned |
| `perception_node` | `embodied_perception` | Event-driven detection/segmentation workers | Planned |
| `scene_node` | `embodied_scene` | Reconstruction, tracking, scene graph | Planned |
| `motion_service_node` | `embodied_motion` | Test/debug wrapper over planning/IK/timing libraries | Planned |
| `skill_server_node` | `embodied_skills` | Catalog skill actions over ROS-independent skill cores | Planned |
| `task_planner_node` | `embodied_task_planning` | Local LLM + deterministic validation/repair | Planned |
| `executive_node` | `embodied_executive` | Behavior-tree supervision/recovery | Planned |
| `eval_node` | `embodied_eval` | Independent evaluator, privileged only in `eval_mode` | Planned |
| `env_probe` (diagnostic) | `embodied_bringup` | Environment dependency diagnostic probe | **Implemented & verified** |

### Planned topics

| Topic | Message type | Publisher | Target rate / trigger | QoS design | Status |
| --- | --- | --- | --- | --- | --- |
| `/clock` | `rosgraph_msgs/msg/Clock` | `sim_node` | ~100 Hz sim time | Reliable/keep-last, standard ROS clock | Planned |
| `/joint_states` | `sensor_msgs/msg/JointState` | `sim_node` | ~100 Hz | Best-effort, small bounded queue | Planned |
| `/tf`, `/tf_static` | `tf2_msgs/msg/TFMessage` | `sim_node` / static publishers | TF conventions | Standard TF2 | Planned |
| `/camera/color/image_raw` | `sensor_msgs/msg/Image` | `sim_node` | Configurable, initially 5–10 Hz target | Sensor-data profile | Planned |
| `/camera/depth/image_raw` | `sensor_msgs/msg/Image` | `sim_node` | Same timestamp as RGB; encoding `32FC1` meters | Sensor-data profile | Planned |
| `/camera/color/camera_info` | `sensor_msgs/msg/CameraInfo` | `sim_node` | With RGB frames | Sensor-data profile | Planned |
| `/camera/depth/camera_info` | `sensor_msgs/msg/CameraInfo` | `sim_node` | With depth frames | Sensor-data profile | Planned |
| `/safety/status` | `embodied_interfaces/msg/SafetyStatus` | `safety_monitor_node` | On change + periodic heartbeat | Reliable, transient-local where appropriate | Planned |
| `/diagnostics` | `diagnostic_msgs/msg/DiagnosticArray` | multiple nodes | Periodic diagnostics | Reliable | Planned |
| `/scene/graph` | `embodied_interfaces/msg/SceneGraph` | `scene_node` | Event-driven | Reliable, transient-local when appropriate | Planned |
| `/scene/markers` | `visualization_msgs/msg/MarkerArray` | `scene_node` | Event-driven/visualization | Reliable | Planned |
| `/perception/debug_image` | `sensor_msgs/msg/Image` | `perception_node` | On demand only | Best-effort | Planned |
| `/executive/status` | `embodied_interfaces/msg/TaskStatus` | `executive_node` | On change + periodic | Reliable | Planned |
| `/bt/snapshot` | Behavior-tree snapshot subject to verified `py_trees_ros` compatibility | `executive_node` | On demand | Conditional; `py_trees_ros` unavailable by default | Planned |

`env_probe` uses `/embodied/env_probe` (`std_msgs/msg/String`) only for the
dependency diagnostic pub/sub self-handshake.

QoS summary: sensor streams (camera images, joint states) use best-effort with
small bounded queues; `/clock`, safety status, and scene/task status use reliable
delivery (transient-local where late joiners need the latest state); debug images
are on-demand best-effort; actions/services use standard reliable ROS 2 QoS with
bounded execution timeouts, while estop/cancel handling must remain independent
of inference callbacks. Exact QoS durability/depth values remain provisional until
implemented and tested with future functional integrations.

### Planned actions and services

- Actions: `/arm_controller/follow_joint_trajectory`
  (`control_msgs/action/FollowJointTrajectory`),
  `/gripper_controller/gripper_cmd` (`control_msgs/action/GripperCommand`),
  `/perception/detect` (`DetectObjects`), `/scene/update` (`UpdateScene`),
  `/skills/execute` (`ExecuteSkill`), `/planner/plan_task` (`PlanTask`),
  `/executive/execute_instruction` (`ExecuteInstruction`).
- Services: `/sim/reset_scenario`, `/safety/trigger_estop`, `/safety/reset`,
  `/motion/solve_ik`, `/motion/plan_joint_path`, `/motion/update_planning_scene`,
  `/scene/get_graph`, and `/sim_eval/get_ground_truth` (**only available when
  explicitly in `eval_mode`**).

## 3. Planned TF hierarchy (verify against actual Menagerie names)

```text
world
├── table
├── panda_link0
│   └── panda_link1
│       └── ...
│           └── panda_link7
│               └── panda_hand
│                   └── panda_hand_tcp
└── camera_link
    └── camera_color_optical_frame
```

**Verified Menagerie naming deviation:** in the pinned
`franka_emika_panda/panda.xml` (commit `c78175...`), bodies are `link0`..`link7`,
`hand`, `left_finger`, `right_finger`; joints are `joint1`..`joint7`,
`finger_joint1`, `finger_joint2`; actuators are `actuator1`..`actuator8`
(`actuator8` drives tendon `split`); keyframe is `home`. No `panda_link0`,
`panda_hand_tcp`, or camera frames exist in the raw model. The planned
simulation integration must map MJCF names to the ROS TF frames and define the
TCP frame/site. The Mink validation uses the actual body frame `hand`.

Object frames derived from observations may be added for debugging and
visualization; they must **never** be populated from privileged simulator ground
truth in autonomous paths.

## 4. Coordinate and sensor conventions

- **Spatial language (D9):** robot-base frame; `+x` forward/away from robot,
  `+y` left, `+z` up; left/right = `±y`; "in front of" = closer to robot; "behind"
  = farther from robot. Stored in `config/robot.yaml`.
- **RGB-D (D10):** depth `32FC1` in meters, aligned with RGB; document
  intrinsics/extrinsics/optical frame; invalid depth (NaN/Inf/non-positive) is
  filtered; production camera calibration is planned for the simulation
  integration. Validation fixture intrinsics:
  `fx=fy=579.4113`, `cx=320`, `cy=240` for 640x480, `fovy=45°`; MuJoCo camera
  looks along local `-Z`, optical frame `+Z` forward with `+Y` down.
- **Inference outputs:** JSON schema-validated by Pydantic; no executable code,
  shell commands, raw actuator commands, or joint trajectories from the LLM.
