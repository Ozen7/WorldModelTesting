#!/bin/bash
#SBATCH -J panoworld-views
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 00:30:00
#SBATCH -o outputs/slurm/%x-%j.out
# PanoWorld's head views re-timed on the GPU (apptainer/panoworld/views_gpu.py; docs/plan.md step 5),
# for runs made on this job's configuration: submit with that configuration's placement, e.g.
#   sbatch --nodelist=cheetah01 slurm/panoworld-views.sbatch /phone/runs/A100-40GB/panoworld-6942866/panoworld
#   sbatch --gres=gpu:nvidia_h100_nvl:1 slurm/panoworld-views.sbatch /phone/runs/H100-NVL/panoworld-6942868/panoworld
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
module load apptainer
export TMP_DIR=/bigtemp/bmz5ds/tmp/slurm-${SLURM_JOB_ID:-$$}
mkdir -p "$TMP_DIR"; trap 'rm -rf "$TMP_DIR"' EXIT
. apptainer/paths.sh
echo "== panoworld-views ${SLURM_JOB_ID:-?} on $(hostname) at $(date -Is); $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
fail=0
for r in "$@"; do
  echo "==== $r"
  apptainer/run.sh worldmirror python - "$r" < apptainer/panoworld/views_gpu.py || { echo "FAILED: $r"; fail=1; }
done
exit $fail
