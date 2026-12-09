#!/usr/bin/env bash
# Rehearsal of the REAL robot back-end against a fake G1 on the loopback interface (DDS domain 1).
#   bash scripts/rehearse_dds.sh <tracker> <original|retone> <cond> [motion] [iface] [robot-scene-tracker]
# e.g. bash scripts/rehearse_dds.sh scalebfm retone weak:legs:0.4
#      bash scripts/rehearse_dds.sh scalebfm retone wrist:2+hands:0.7 M06    (the fake robot carries the strapped masses)
# Extra options: RETONE_CLI_ARGS="--scalebfm-root odom"  RETONE_FAKE_ARGS="--state-hz 1042 --viewer" (viewer on macOS: mjpython)
# Nothing here can reach a real robot: the fake robot refuses domain 0 and --unattended is refused on domain 0.
set -uo pipefail
cd "$(dirname "$0")/.."
[ -f .venv/bin/activate ] && source .venv/bin/activate
TR=${1:-sonic}; MODE=${2:-original}; COND=${3:-nominal}; MOTION=${4:-M01}
IF=${5:-$([ "$(uname)" = Darwin ] && echo lo0 || echo lo)}
SCENE=${6:-$TR}
RETONE=(); [ "$MODE" = retone ] && RETONE=(--retone)
mkdir -p logs/rehearsal
python -m retone_deploy fake-robot --robot g1 --tracker "$SCENE" --domain 1 --iface "$IF" --duration 80 --cond "$COND" ${RETONE_FAKE_ARGS:-} \
    > "logs/rehearsal/fake_g1_$SCENE.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null' EXIT
sleep 5
python -m retone_deploy run --real --domain 1 --iface "$IF" --no-release-mode --unattended \
    --tracker "$TR" ${RETONE[@]+"${RETONE[@]}"} --cond "$COND" --motion "$MOTION" ${RETONE_CLI_ARGS:-} --out logs/rehearsal 2>&1 \
    | grep -v '^   holding the stand pose\|^   the policy is balancing'
wait $SERVER
tail -n 1 "logs/rehearsal/fake_g1_$SCENE.log"
