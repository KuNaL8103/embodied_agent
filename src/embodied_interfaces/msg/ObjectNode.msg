# Object node in a structured spatial scene graph.
# object_id is a persistent scene-level identifier independent of frame-local
# detection IDs and simulator names. geometry_msgs/Pose pose is expressed in
# header.frame_id of SceneGraph; geometry_msgs/Vector3 size is estimated extent
# in meters.
string object_id
string label
geometry_msgs/Pose pose           # Pose in header.frame_id of SceneGraph
geometry_msgs/Vector3 size        # Estimated extent in meters
string frame_id
float32 confidence
bool tracked
builtin_interfaces/Time last_seen

# Extended scene-understanding fields.
string[] frame_local_detection_ids  # Frame-local perception detection IDs merged into this node
string[] aliases                    # Alternative semantic labels preserved across merged detections
string color                        # Predicted color label or "unknown"
float32 color_confidence
bool color_unknown
bool color_ambiguous
string node_kind                    # semantic_object | unknown_obstacle | visual_region
bool is_unknown_obstacle            # True for depth-derived unlabeled obstacles
string shape                        # box | cylinder | sphere | container | tray | cup | elongated | irregular | unknown_obstacle | visual_region
float32 yaw_rad                     # Canonical yaw estimate (radians) when observable
bool yaw_observable                 # False for rotationally symmetric objects
float32 yaw_period_rad              # Symmetry period of yaw (0 if unobservable)
geometry_msgs/Vector3 footprint_center_xy
float32 footprint_yaw_rad
float32 footprint_length_m
float32 footprint_width_m
float32 footprint_area_m2
float32 volume_m3
bool geometry_valid
float32 geometry_quality            # Observation-derived geometry quality in [0, 1]
string[] geometry_rejection_reasons
string[] flags
float32 semantic_confidence         # Detector semantic confidence (not 3D quality)
float32 identity_confidence         # Association/label/geometry identity confidence
geometry_msgs/Vector3 position_uncertainty_m
geometry_msgs/Vector3 dimension_uncertainty_m
bool partial_observation
float32 occlusion_boundary_fraction
string visibility_state             # VISIBLE | OCCLUDED | UNOBSERVED
string tracking_state               # TENTATIVE | CONFIRMED | LOST | STALE
string source_observation_id
float64 timestamp_s
string support_surface              # "table", an object id, or "unknown"
float32 support_height_m
float32 candidate_graspable_width_m
bool manipulation_eligible
bool collision_relevant
string interior_json                # Observed/inferred container interior geometry JSON (empty if none)
string measured_quantities_json     # Measured geometric quantities JSON
string inferred_quantities_json     # Explicitly inferred quantities JSON
string point_cloud_sample_json      # Bounded deterministic instance point-cloud sample (world meters)
string[] manipulation_ineligibility_reasons  # Structured eligibility rejection reasons
