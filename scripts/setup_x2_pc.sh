#!/usr/bin/env bash
# Everything the control PC of the AgiBot X2 needs, in one go (Ubuntu 22.04 + ROS 2 Humble installed natively):
#
#   sudo apt install ros-humble-ros-base ros-humble-rmw-fastrtps-cpp ros-humble-joy python3-colcon-common-extensions python3-venv
#   bash scripts/setup_x2_pc.sh
#
# 1. builds the vendor's message package aimdk_msgs (scripts/setup_x2_ros2.sh) into ros2_ws/
# 2. creates .venv from the system's python3.10 with --system-site-packages (the bridge process imports rclpy, which
#    is built for that interpreter) and installs requirements-x2.txt, torch (CPU build, for ReTone) and this package
# 3. fetches the X2 part of the assets (scripts/fetch_assets.sh x2): MorphMimic, the X2 models and motions, and the
#    ReTone adapter retone/morphmimic_x2
# 4. prints the lines every terminal needs
# Set PIP_INDEX_URL for a mirror and TORCH_INDEX_URL for torch's (default https://download.pytorch.org/whl/cpu: the
# adapter runs on the CPU).  Docs: docs/X2.md.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f /opt/ros/humble/setup.bash ] || { echo "ROS 2 Humble not found in /opt/ros/humble (see the apt line at the top)"; exit 1; }
set +u; source /opt/ros/humble/setup.bash; set -u
/usr/bin/python3 -c 'import sys; assert sys.version_info[:2] == (3, 10), "Ubuntu 22.04 python3.10 expected, got " + sys.version'

bash scripts/setup_x2_ros2.sh

if [ ! -x .venv/bin/python ]; then
  /usr/bin/python3 -m venv --system-site-packages .venv
fi
.venv/bin/python -m pip install -q --upgrade pip
.venv/bin/python -m pip install -q -r requirements-x2.txt
# ReTone needs torch; the adapter is small and runs on the CPU, so the CPU build (about 200 MB instead of several GB)
if ! .venv/bin/python -c "import torch" 2>/dev/null; then
  .venv/bin/python -m pip install -q torch --index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cpu}" \
    || .venv/bin/python -m pip install -q torch \
    || echo "WARNING: torch could not be installed: the X2 runs with the official gains only (--retone is refused)"
fi
.venv/bin/python -m pip install -q -e .

if [ "${SKIP_ASSETS:-0}" != 1 ]; then
  PATH="$PWD/.venv/bin:$PATH" bash scripts/fetch_assets.sh x2
fi
.venv/bin/python - <<'PY'
import mujoco, numpy, onnxruntime
print("OK  numpy", numpy.__version__, " mujoco", mujoco.__version__, " onnxruntime", onnxruntime.__version__)
try:
    import torch
    print("OK  torch", torch.__version__, "(ReTone)")
except ImportError:
    print("NO torch: --retone is refused on this PC")
from retone_deploy.catalog import availability
print("ReTone under morphmimic_x2:", availability("morphmimic_x2")["retone_problem"] or "available")
PY
.venv/bin/python -c "import rclpy; print('rclpy OK')"
cat <<EOF

Every terminal, before using the robot:
  source /opt/ros/humble/setup.bash
  source $PWD/ros2_ws/install/local_setup.bash
  source $PWD/.venv/bin/activate
  export ROS_DOMAIN_ID=<the robot's>  RMW_IMPLEMENTATION=rmw_fastrtps_cpp      (docs/X2.md, section 4)
Rehearsal without the robot:  ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=77 python scripts/rehearse_x2.py
EOF
