#!/usr/bin/env bash
# One-time environment setup of the computer that drives the Unitree G1.   bash scripts/setup_g1.sh
# Tested on macOS (Apple silicon); the same steps work on Linux.
#
# Needs a Python 3.10 interpreter: unitree_sdk2py pins cyclonedds==0.10.2, whose newest macOS arm64 wheel is cp310.
# Looked for, in order:  $RETONE_PY310,  ./.python310/bin/python3.10 (a standalone build unpacked into the
# project),  python3.10 on PATH,  conda.  Packages are installed into ./.venv (nothing system-wide).
# Set PIP_INDEX_URL to use a mirror.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=""
for cand in "${RETONE_PY310:-}" "$PWD/.python310/bin/python3.10" "$(command -v python3.10 || true)"; do
  if [ -n "$cand" ] && [ -x "$cand" ]; then PY="$cand"; break; fi
done
if [ -z "$PY" ] && command -v conda >/dev/null 2>&1; then
  conda create -y -p "$PWD/.conda310" python=3.10 && PY="$PWD/.conda310/bin/python"
fi
if [ -z "$PY" ]; then
  echo "No Python 3.10 found. Either  brew install python@3.10 ,  or unpack a standalone build:"
  echo "  https://github.com/astral-sh/python-build-standalone/releases  (cpython-3.10.*-aarch64-apple-darwin-install_only.tar.gz)"
  echo "  mkdir .python310 && tar xzf <file> -C .python310 --strip-components 1"
  exit 1
fi
"$PY" -c 'import sys; assert sys.version_info[:2] == (3, 10), sys.version'
"$PY" -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
pip install -q --upgrade pip
pip install -q -r requirements-g1.txt
# Unitree SDK (python).  Editable install (the package's __init__ imports sub-packages that a regular install
# does not ship) and --no-deps (its only other dependency is opencv-python, not needed here).
if [ ! -d third_party/unitree_sdk2_python ]; then
  mkdir -p third_party
  git clone --depth 1 https://github.com/unitreerobotics/unitree_sdk2_python third_party/unitree_sdk2_python
fi
pip install -q --no-deps -e third_party/unitree_sdk2_python
pip install -q --no-deps -e .
python - <<'PY'
import platform, numpy, torch, mujoco, onnxruntime, cyclonedds, unitree_sdk2py
print("OK", platform.machine(), "python", platform.python_version(), "numpy", numpy.__version__, "torch", torch.__version__,
      "mujoco", mujoco.__version__, "onnxruntime", onnxruntime.__version__)
PY
echo "Activate with:  source .venv/bin/activate"
echo "Next:           bash scripts/fetch_assets.sh"
