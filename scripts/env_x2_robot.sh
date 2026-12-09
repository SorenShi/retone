# Source in every terminal that talks to the REAL X2 (this PC wired to the robot's development port, 10.0.1.2/24):
#     source scripts/env_x2_robot.sh
# 1. the ROS 2 env of this PC: <repo>/env_x2.sh (the two lines printed by scripts/setup_x2_ros2.sh: activate the ROS
#    env, source ros2_ws/install/local_setup.bash), or the file named by X2_ROS_ENV;
# 2. the robot's DDS settings, as read on an X2 Ultra -N, firmware v1.1.1 (ssh agi@10.0.1.41
#    'cat /home/agi/.aima/env/bashrc'): Fast DDS, domain 0 (override: X2_ROBOT_DOMAIN_ID), never ROS_LOCALHOST_ONLY;
#    the Fast DDS profile scripts/x2_fastdds.xml (override: X2_FASTDDS_XML).
# For rehearsals with the FAKE robot do NOT source this: export ROS_DOMAIN_ID=77 ROS_LOCALHOST_ONLY=1 instead.
_x2_here="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
_x2_env="${X2_ROS_ENV:-$_x2_here/../env_x2.sh}"
if [ -f "$_x2_env" ]; then
    source "$_x2_env"
else
    echo "env_x2_robot.sh: no ROS env at $_x2_env (write it from the output of scripts/setup_x2_ros2.sh, or set X2_ROS_ENV)" >&2
fi
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_DOMAIN_ID="${X2_ROBOT_DOMAIN_ID:-0}"
export FASTRTPS_DEFAULT_PROFILES_FILE="${X2_FASTDDS_XML:-$_x2_here/x2_fastdds.xml}"
unset ROS_LOCALHOST_ONLY _x2_here _x2_env
