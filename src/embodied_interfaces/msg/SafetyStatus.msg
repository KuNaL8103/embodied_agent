# Current safety state published by safety_monitor_node (provisional v0 interface).
builtin_interfaces/Time stamp
string state            # NOMINAL | DEGRADED | ESTOP | FAULT
bool estop_engaged
string[] active_faults
string message
