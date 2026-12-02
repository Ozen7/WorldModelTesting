#!/bin/bash
#SBATCH -J display5hz
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 06:00:00
#SBATCH -o outputs/slurm/%x-%j.out
# Stability at 5 Hz (user, 2026-12-02): for each folder given (as the containers see it), keep every
# other frame of its 10 Hz video (docker/phone/display_5hz.py: what is on screen every 0.2 s) and run
# stability/warp_error.py on it -> <dir>/display5hz/stability/. Model runs (/phone/runs/<config>/<run>/<model>)
# use worldmirror.sif, as their 10 Hz stability did; post-processed variants (/pp/<config>/<run>/<model>/<variant>)
# use postproc.sif, as theirs did, and their summary is copied next to the 10 Hz one under outputs/phone.
# The metric does not depend on the GPU; any free one is used.
#   sbatch slurm/display5hz.sbatch /phone/runs/H100-NVL/moverse-6942756/moverse /pp/H100-NVL/moverse-6942756/moverse/interp60 ...
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
module load apptainer
export TMP_DIR=/bigtemp/bmz5ds/tmp/slurm-${SLURM_JOB_ID:-$$}
mkdir -p "$TMP_DIR"; trap 'rm -rf "$TMP_DIR"' EXIT
. apptainer/paths.sh
mkdir -p "$CACHE_DIR/torch"
export APPTAINER_BIND="$CACHE_DIR/torch:/torch-home${APPTAINER_BIND:+,$APPTAINER_BIND}"
echo "== display5hz job ${SLURM_JOB_ID:-?} on $(hostname) at $(date -Is); $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
fail=0
for r in "$@"; do
  echo "==== $r"
  case $r in
    /pp/*) img=postproc ;;
    *) img=worldmirror ;;
  esac
  apptainer/run.sh $img python - "$r" < docker/phone/display_5hz.py \
    && apptainer/run.sh $img python - --torch-home /torch-home --video "$r/display5hz/lossless.mkv" \
         --poses "$r/display5hz/lossless.json" --out "$r/display5hz/stability" \
         --label "${r#/*/} on screen every 0.2 s" < stability/warp_error.py \
    || { echo "FAILED: $r"; fail=1; continue; }
  if [[ $img == postproc ]]; then
    rel=${r#/pp/}; v=$(basename "$rel"); m=$(dirname "$rel")       # <config>/<run>/<model>
    if [[ $m == */postproc-live-* ]]; then
      host=outputs/phone/runs/$m-$v; f=postproc_stability_5hz.json   # <config>/postproc-live-<job>/<model>-<variant>
    else
      host=outputs/phone/runs/$m/postproc/$v; f=stability_5hz.json
    fi
    cp "$DATA_DIR/postproc/$rel/display5hz/stability/summary.json" "$host/$f" || { echo "FAILED copy: $r"; fail=1; }
  fi
done
exit $fail
