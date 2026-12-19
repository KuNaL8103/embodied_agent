# Directed spatial relation between two scene object nodes (decision D9
# robot-centric convention: panda_link0 +x forward, +y left, +z up).
string subject_id
string predicate          # left_of, right_of, in_front_of, behind, near, inside, on_top_of, supported_by, larger_than, smaller_than, obstructing
string object_id
float32 confidence
string status             # ASSERTED | UNCERTAIN | UNKNOWN
string evidence_json      # Geometric evidence and thresholds used
