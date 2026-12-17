# Sent to the driver, not an acknowledgement of physical execution.
builtin_interfaces/Time stamp
uint64 session_id
uint64 sequence
# Manual gripper targets have has_joints=false and sequence=0.
bool has_joints
float32[7] joints
float64 scale
bool has_opening
float32 opening
