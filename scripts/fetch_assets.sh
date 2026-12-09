#!/usr/bin/env bash
# Download model weights, robot models and motions into assets/ (or $RETONE_DEPLOY_ASSETS).
#
#     bash scripts/fetch_assets.sh sonic           # quick start: SONIC + G1 motions + the ReTone adapters (115 MB)
#     bash scripts/fetch_assets.sh g1              # the Unitree G1 trackers hosted with this release (210 MB)
#     bash scripts/fetch_assets.sh x2              # the AgiBot X2 part (190 MB)
#     bash scripts/fetch_assets.sh sonic hgpt      # single trackers: sonic supermimic hgpt scalebfm holomotion
#     bash scripts/fetch_assets.sh                 # everything hosted
#
# Every part is one archive <part>.tar.gz with a checksum manifest inside (assets/manifests/<part>.json).  The ReTone
# adapters (retone-adapters, 18 MB, all trackers) and the motions of the robot are always fetched.
#
# The archives are on Hugging Face (SorenShi/ReTone, folder deploy/v1.0.0).  Behind a mirror, set HF_ENDPOINT as you
# would for huggingface_hub (e.g. export HF_ENDPOINT=https://hf-mirror.com); RETONE_ASSETS_URL overrides the whole URL.
#
# ScaleBFM and HoloMotion are not mirrored (no redistribution licence found / 1.5 GB): the script says so and
# docs/ASSETS.md tells where their official files are and where to put them.
set -euo pipefail
cd "$(dirname "$0")/.."

HF="${HF_ENDPOINT:-https://huggingface.co}"
RETONE_ASSETS_URL="${RETONE_ASSETS_URL:-${HF%/}/SorenShi/ReTone/resolve/main/deploy/v1.0.0}"
DEST="${RETONE_DEPLOY_ASSETS:-assets}"

G1_HOSTED="sonic supermimic hgpt"
PARTS=()
add() { for p in "$@"; do case " ${PARTS[*]:-} " in *" $p "*) ;; *) PARTS+=("$p") ;; esac; done; }
[ $# -eq 0 ] && set -- all
for arg in "$@"; do
  case "$arg" in
    all)  add retone-adapters motions-g1 $G1_HOSTED motions-x2 x2 ;;
    g1)   add retone-adapters motions-g1 $G1_HOSTED ;;
    x2)   add retone-adapters motions-x2 x2 ;;
    sonic|supermimic|hgpt|scalebfm|holomotion) add retone-adapters motions-g1 "$arg" ;;
    *) echo "unknown part '$arg' (all | g1 | x2 | sonic | supermimic | hgpt | scalebfm | holomotion)"; exit 2 ;;
  esac
done

mkdir -p "$DEST"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
MISSING=()
for part in "${PARTS[@]}"; do
  echo "== $part"
  if curl -fL --retry 3 --progress-bar -o "$TMP/$part.tar.gz" "$RETONE_ASSETS_URL/$part.tar.gz"; then
    tar -xzf "$TMP/$part.tar.gz" -C "$DEST"
    rm -f "$TMP/$part.tar.gz"
  else
    echo "   not hosted at $RETONE_ASSETS_URL"
    MISSING+=("$part")
  fi
done
if [ ${#MISSING[@]} -gt 0 ]; then
  echo
  echo "Not downloaded: ${MISSING[*]}"
  echo "docs/ASSETS.md lists the official source of every tracker and where its files go."
fi
"${PYTHON:-python}" -m retone_deploy.tools.verify_assets      # run with the project's environment active
