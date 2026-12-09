#!/usr/bin/env bash
# ROS 2 side of the AgiBot X2 back-end: builds the vendor's message package (aimdk_msgs) for this PC with colcon
# and prints the two `source` lines every terminal needs before `retone_deploy.robots.x2.*` is used.
#
# A. The supported set-up (AimDK docs 4.2.3): Ubuntu 22.04 + ROS 2 Humble installed natively.
#      sudo apt install ros-humble-ros-base ros-humble-rmw-fastrtps-cpp ros-humble-joy python3-colcon-common-extensions
#      scripts/setup_x2_ros2.sh
#    The Python that runs retone_deploy must then be the system's python3.10 (rclpy is built for it): create the
#    project's virtual environment with /usr/bin/python3 -m venv.
#
# B. No native Humble (another distribution, no root): RoboStack in a micromamba environment.
#      scripts/setup_x2_ros2.sh --robostack /path/to/ros_humble
#    The recipe that worked on an Ubuntu 24.04 machine: micromamba from github.com/mamba-org/micromamba-releases,
#    channels https://repo.prefix.dev/robostack-humble + conda-forge (set CONDA_FORGE to use a mirror),
#    --no-rc --override-channels so that a ~/.condarc cannot interfere; result: ROS 2 Humble (rclpy 3.3.22) on
#    Python 3.14; then pip install mujoco onnxruntime for the fake robot.
#    retone_deploy must then run with THAT environment's python.
#
# Environment:
#   AIMDK_MSGS_SRC   message package to build (default third_party/aimdk_msgs = the definitions of SDK v1.1.0).
#                    The definitions must match the robot's firmware: for another firmware point this at
#                    <its SDK>/src/aimdk_msgs (or simply source that SDK's own install instead of ours).
#   X2_ROS_WS        colcon workspace (default <repo>/ros2_ws)
#   JOBS             parallel compile jobs (default 4; the 121 interfaces take about 2.5 minutes with 4)
#   CONDA_FORGE      conda-forge channel URL for --robostack (default conda-forge)
set -eo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="${AIMDK_MSGS_SRC:-$REPO/third_party/aimdk_msgs}"
WS="${X2_ROS_WS:-$REPO/ros2_ws}"
JOBS="${JOBS:-4}"
ROBOSTACK=""
if [ "${1:-}" = "--robostack" ]; then
  ROBOSTACK="${2:?usage: setup_x2_ros2.sh --robostack <directory for micromamba and the environment>}"
elif [ -n "${1:-}" ]; then
  sed -n '2,29p' "${BASH_SOURCE[0]}"; exit 2
fi
[ -f "$SRC/package.xml" ] || { echo "no package.xml in $SRC"; exit 1; }

if [ -n "$ROBOSTACK" ]; then
  mkdir -p "$ROBOSTACK/bin"
  MM="$ROBOSTACK/bin/micromamba"
  if [ ! -x "$MM" ]; then
    echo "== fetching micromamba"
    curl -fsSL --retry 3 -o "$MM" https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64
    chmod +x "$MM"
  fi
  export MAMBA_ROOT_PREFIX="$ROBOSTACK/mamba" CONDA_PKGS_DIRS="$ROBOSTACK/mamba/pkgs"
  if [ ! -f "$ROBOSTACK/env/setup.bash" ]; then
    echo "== creating the ROS 2 Humble environment in $ROBOSTACK/env (about 530 MB of downloads)"
    "$MM" create -y --no-rc --override-channels -p "$ROBOSTACK/env" \
      -c https://repo.prefix.dev/robostack-humble -c "${CONDA_FORGE:-conda-forge}" \
      ros-humble-ros-base ros-humble-joy ros-humble-rmw-fastrtps-cpp ros-humble-rmw-cyclonedds-cpp ros-humble-nav-msgs \
      colcon-common-extensions cmake make ninja compilers numpy
  fi
  eval "$("$MM" shell hook -s bash)"
  micromamba activate "$ROBOSTACK/env"
  LINE1="export MAMBA_ROOT_PREFIX=$ROBOSTACK/mamba; eval \"\$($MM shell hook -s bash)\"; micromamba activate $ROBOSTACK/env"
else
  if [ ! -f /opt/ros/humble/setup.bash ]; then
    echo "ROS 2 Humble is not installed in /opt/ros/humble."
    echo "  Ubuntu 22.04:  sudo apt install ros-humble-ros-base ros-humble-rmw-fastrtps-cpp ros-humble-joy python3-colcon-common-extensions"
    echo "  elsewhere:     $0 --robostack <directory>"
    exit 1
  fi
  source /opt/ros/humble/setup.bash
  LINE1="source /opt/ros/humble/setup.bash"
fi
command -v colcon >/dev/null || { echo "colcon not found (sudo apt install python3-colcon-common-extensions)"; exit 1; }

mkdir -p "$WS/src"
ln -sfn "$SRC" "$WS/src/aimdk_msgs"
echo "== building aimdk_msgs from $SRC in $WS ($JOBS jobs)"
( cd "$WS" && MAKEFLAGS="-j$JOBS" colcon build --packages-select aimdk_msgs --parallel-workers 1 --cmake-args -DBUILD_TESTING=OFF )
source "$WS/install/local_setup.bash"
python3 - <<'EOF'
import sys
import rclpy
from aimdk_msgs.msg import JointCommandArray, JointStateArray, PmuState, SmSystemState
from aimdk_msgs.srv import GetMcAction, GetSystemState, MigrateSystemState, SetMcAction
from sensor_msgs.msg import Imu, Joy
print(f"== ok: rclpy and aimdk_msgs import with python {sys.version_info.major}.{sys.version_info.minor} ({sys.executable})")
EOF

cat <<EOF

Every terminal that runs the X2 tools needs these two lines first:

    $LINE1
    source $WS/install/local_setup.bash

and, to talk to the ROBOT (wired to its development port, this PC at 10.0.1.2/24), the DDS settings of the robot's
development computer - they are not documented, read them there once:
    ssh agi@10.0.1.41 'cat /home/agi/.aima/env/bashrc; echo \$ROS_DOMAIN_ID \$RMW_IMPLEMENTATION \$FASTRTPS_DEFAULT_PROFILES_FILE'
    export RMW_IMPLEMENTATION=rmw_fastrtps_cpp      # the robot's system uses Fast DDS
    export ROS_DOMAIN_ID=<as on the robot>          # and never ROS_LOCALHOST_ONLY=1
For rehearsals with the FAKE robot instead:
    export ROS_DOMAIN_ID=77 ROS_LOCALHOST_ONLY=1     # nothing leaves this PC
    python scripts/rehearse_x2.py
EOF
