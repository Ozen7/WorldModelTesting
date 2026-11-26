#!/usr/bin/env bash
# Submit one job to one of the study's GPU configurations (docs/plan.md), pinned to its node with
# --nodelist, one GPU per job. Run from the repo root on portal.
#   bash slurm/submit.sh <job> <RTX-5080|A100-40GB|A100-80GB|H100-NVL|all> [more sbatch options]
#   jobs: matrix-game-4 moverse hyworld-pano panoworld worldmirror matrix-game-2 check stability
set -euo pipefail
cd "$(dirname "$0")/.."
job=${1:?usage: slurm/submit.sh <job> <configuration|all> [sbatch options]}
cfg=${2:?usage: slurm/submit.sh <job> <configuration|all> [sbatch options]}
shift 2
[[ -f slurm/$job.sbatch ]] || { echo "no slurm/$job.sbatch" >&2; exit 2; }
node() {
  case $1 in
    RTX-5080) echo nekomata01 ;; A100-40GB) echo cheetah01 ;;
    A100-80GB) echo cheetah04 ;; H100-NVL) echo serval08 ;;
    *) echo "unknown configuration '$1'" >&2; return 2 ;;
  esac
}
cfgs=("$cfg"); [[ $cfg != all ]] || cfgs=(RTX-5080 A100-40GB A100-80GB H100-NVL)
for c in "${cfgs[@]}"; do
  n=$(node "$c")
  printf '%-14s %-10s %-11s ' "$job" "$c" "$n"
  sbatch --nodelist="$n" "$@" "slurm/$job.sbatch"
done
