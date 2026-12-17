# ROS time. Both fields refer to this sample, not the entire prediction chunk.
builtin_interfaces/Time stamp
builtin_interfaces/Time valid_until
uint64 session_id
uint64 sequence
# joint1 through joint7, radians
float64[7] joints
bool uses_gripper
uint8 gripper_motor_id
float32 opening
