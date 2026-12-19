# Structured spatial scene graph published by scene_node.
std_msgs/Header header
string scene_id
ObjectNode[] objects
SpatialRelation[] relations

# Scene-level metadata.
string schema_version
uint64 scene_version
uint64 reset_generation
string observation_id
float64 observation_timestamp_s
float64 completion_timestamp_s
string frame_id
string robot_base_frame
string scene_freshness        # CURRENT | STABLE_AGED | STALE | RESET_INVALIDATED | TF_UNAVAILABLE
bool planning_usable
string scene_quality          # NOMINAL | UNCERTAIN | DEGRADED | INVALID
string processing_status     # OK | DEGRADED | FAILED
string source_mode            # live_ros | offline_artifact_replay | synthetic_fixture
string config_hash
string table_plane_json
string obstacle_summary_json
string relation_summary_json
string tracking_summary_json
string rejected_detections_json
string stage_timings_json
string warnings_json
string known_limitations_json
string abstentions_json
string metadata_json
