#!/usr/bin/env bash
# Submit one job to one of the study's GPU configurations (docs/plan.md), one GPU per job: pinned
# to its node with --nodelist, except H100-NVL (any H100 NVL node). Run from the repo root on portal.
#   bash slurm/submit.sh <job> <RTX-5080|A100-40GB|A100-80GB|H100-NVL|all> [more sbatch options]
#   jobs: matrix-game-4 moverse hyworld-pano panoworld worldmirror matrix-game-2 check stability
set -euo pipefail
cd "$(dirname "$0")/.."
job=${1:?usage: slurm/submit.sh <job> <configuration|all> [sbatch options]}
cfg=${2:?usage: slurm/submit.sh <job> <configuration|all> [sbatch options]}
shift 2
[[ -f slurm/$job.sbatch ]] || { echo "no slurm/$job.sbatch" >&2; exit 2; }
# where <configuration>: the sbatch option that places the job. H100-NVL takes any H100 NVL node
# (serval03, serval06-09; user's decision), the others are pinned to one node.
where() {
  case $1 in
    RTX-5080) echo --nodelist=nekomata01 ;; A100-40GB) echo --nodelist=cheetah01 ;;
    A100-80GB) echo --nodelist=cheetah04 ;; H100-NVL) echo --gres=gpu:nvidia_h100_nvl:1 ;;
    *) echo "unknown configuration '$1'" >&2; return 2 ;;
  esac
}
cfgs=("$cfg"); [[ $cfg != all ]] || cfgs=(RTX-5080 A100-40GB A100-80GB H100-NVL)
for c in "${cfgs[@]}"; do
  w=$(where "$c")
  printf '%-14s %-10s %-28s ' "$job" "$c" "$w"
  sbatch "$w" "$@" "slurm/$job.sbatch"
done
