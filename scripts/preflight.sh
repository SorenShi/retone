#!/usr/bin/env bash
# Everything that can be verified WITHOUT the robot, in one go (Unitree G1).  Run it the evening before, and again
# after any change to the code or the assets.  About 10 minutes.  Nothing here can reach a real robot: the fake robot
# refuses DDS domain 0 and unattended runs are refused on domain 0.
#
#     bash scripts/preflight.sh
#
# Close other heavy applications first: the rehearsals are real time.
set -uo pipefail
cd "$(dirname "$0")/.."
[ -f .venv/bin/activate ] && source .venv/bin/activate
mkdir -p logs/preflight
LOG=logs/preflight/$(date +%Y%m%d_%H%M%S).log
FAILED=()
step() {  # name, command...
  local name=$1; shift
  printf '%-64s' "$name ..."
  if "$@" >> "$LOG" 2>&1; then echo "ok"; else echo "FAILED"; FAILED+=("$name"); fi
  echo "===== end of: $name =====" >> "$LOG"
}
rehearse() {  # tracker, mode, [fake-robot arguments]: one trial against a fake G1; passes when the trial completes
  RETONE_FAKE_ARGS="${3:-}" bash scripts/rehearse_dds.sh "$1" "$2" nominal M01 | tee /dev/stderr | grep -q '^SUCCESS'
}
echo "log: $LOG"
step "assets match their manifests, official gains cross-check"      python -m retone_deploy.tools.verify_assets
step "unit and end-to-end simulation tests"                          python -m pytest -q tests
step "compute time per control step (p99 < 8 ms)"                    python -m retone_deploy.tools.bench_timing
step "robots and trackers are registered"                            python -m retone_deploy list
for tr in ${PREFLIGHT_TRACKERS:-sonic supermimic}; do
  step "fake G1 over DDS, $tr, official gains"                       rehearse "$tr" original
  step "fake G1 over DDS, $tr, ReTone"                               rehearse "$tr" retone
  step "the same with a 1042 Hz state stream, $tr, ReTone"           rehearse "$tr" retone "--state-hz 1042"
done
echo
grep -h "^SUCCESS\|^FAIL\|passed\|worst p99\|^OK" "$LOG" | sed 's/^/   /'
if [ ${#FAILED[@]} -eq 0 ]; then
  echo "PREFLIGHT PASSED  ($(date))"
else
  echo "PREFLIGHT FAILED: ${FAILED[*]}"
  echo "see $LOG"
  exit 1
fi
