# High-level task execution status published by executive_node (provisional v0).
builtin_interfaces/Time stamp
string task_id
string state            # IDLE | RUNNING | SUCCEEDED | FAILED | CANCELED | RECOVERING
string current_skill
float32 progress        # Fraction in [0.0, 1.0]
string message
