#!/bin/bash
#SBATCH -J display10hz
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH -o outputs/slurm/%x-%j.out
# Stability at 10 Hz (docs/plan.md step 5): for each run given (folders under outputs/phone/, as the
# containers see them: /phone/runs/<config>/<run>/<model>), write what is on screen every 0.1 s
# (docker/phone/display_10hz.py, from the run's comparable.json) and run stability/warp_error.py on
# it -> <run>/display10hz/stability/. The metric does not depend on the GPU; any free one is used.
#   sbatch slurm/display10hz.sbatch /phone/runs/H100-NVL/moverse-6942756/moverse ...
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
module load apptainer
export TMP_DIR=/bigtemp/bmz5ds/tmp/slurm-${SLURM_JOB_ID:-$$}
mkdir -p "$TMP_DIR"; trap 'rm -rf "$TMP_DIR"' EXIT
. apptainer/paths.sh
mkdir -p "$CACHE_DIR/torch"
export APPTAINER_BIND="$CACHE_DIR/torch:/torch-home${APPTAINER_BIND:+,$APPTAINER_BIND}"
echo "== display10hz job ${SLURM_JOB_ID:-?} on $(hostname) at $(date -Is); $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
fail=0
for r in "$@"; do
  echo "==== $r"
  apptainer/run.sh worldmirror python - "$r" < docker/phone/display_10hz.py \
    && apptainer/run.sh worldmirror python - --torch-home /torch-home --video "$r/display10hz/lossless.mkv" \
         --poses "$r/display10hz/lossless.json" --out "$r/display10hz/stability" \
         --label "$(basename "$(dirname "$r")") on screen every 0.1 s" < stability/warp_error.py \
    || { echo "FAILED: $r"; fail=1; }
done
exit $fail
