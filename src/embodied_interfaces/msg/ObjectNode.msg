# Object node in a structured spatial scene graph (provisional v0).
string object_id
string label
geometry_msgs/Pose pose           # Pose in header.frame_id of SceneGraph
geometry_msgs/Vector3 size        # Estimated extent in meters
string frame_id
float32 confidence
bool tracked
builtin_interfaces/Time last_seen
