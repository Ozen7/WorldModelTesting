# Sourced by every slurm/*.sbatch job (submit them from the repo root on portal, see slurm/README.md).
#
# Sets up the job: loads Apptainer, reads apptainer/paths.sh, gives the containers a /tmp of
# their own (TMP_DIR=/bigtemp/bmz5ds/tmp/slurm-<job id>, deleted at the end), names the GPU
# (GPU_TAG) and the study's configuration (CONFIG, from the node: docs/plan.md), records the
# node, driver and GPU in the job log, and defines `step`, which runs one part of a job, times it
# and keeps going when it fails, so one broken step does not cost the rest of the allocation. A
# summary goes to outputs/slurm/<job name>-<job id>.tsv.
#
# Every job writes into its own folder, never reused (job IDs are unique), so no result is ever
# overwritten (docs/plan.md): RUN_TAG=<CONFIG>/<job name>-<job id>,
#   head-motion runs   outputs/phone/runs/<RUN_TAG>/<model>/   (/phone/runs/... in the containers)
#   model outputs      outputs/<model>/runs/<RUN_TAG>/          (/outputs/runs/... in the containers)
set -uo pipefail

repo=${SLURM_SUBMIT_DIR:-$PWD}
cd "$repo"
[[ -f apptainer/paths.sh ]] || { echo "submit from the repo root: sbatch slurm/<job>.sbatch" >&2; exit 2; }

module purge >/dev/null 2>&1 || true
module load apptainer

# Jobs on different nodes must not share a /tmp (fixed file names would collide).
export TMP_DIR=/bigtemp/bmz5ds/tmp/slurm-${SLURM_JOB_ID:-$$}
mkdir -p "$TMP_DIR"
trap 'rm -rf "$TMP_DIR"' EXIT
. apptainer/paths.sh

# The trace every head-motion run replays (Who Is Alyx, player 43, 10 s at 5:00).
MOTION_HOST=$repo/outputs/phone/a100/alyx-p43-0500/motion.json
MOTION=/phone/a100/alyx-p43-0500/motion.json            # the same file inside the containers
[[ -f $MOTION_HOST ]] || { echo "missing $MOTION_HOST (docker/phone/headset_to_actions.py)" >&2; exit 2; }

# GPU_TAG: e.g. a100-sxm4-40gb, a100-pcie-40gb, h100-nvl. Head-motion output goes to
# outputs/phone/<GPU_TAG>/alyx-p43-0500/<model>/, so runs on different GPUs never overwrite each other.
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader -i 0 | head -1)
GPU_MEM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0 | head -1)
GPU_CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i 0 | head -1)
GPU_TAG=$(echo "${GPU_NAME#NVIDIA }" | tr 'A-Z ' 'a-z-' | tr -cd 'a-z0-9-')
# CONFIG: the study's configuration label for this node (docs/plan.md); anything else is "other-<gpu>".
case ${SLURMD_NODENAME:-$(hostname -s)} in
  nekomata0[12]) CONFIG=RTX-5080 ;;
  cheetah01)     CONFIG=A100-40GB ;;
  cheetah04)     CONFIG=A100-80GB ;;
  serval0[3-9])  CONFIG=H100-NVL ;;
  *)             CONFIG=other-$GPU_TAG ;;
esac
RUN_TAG=$CONFIG/${SLURM_JOB_NAME:-job}-${SLURM_JOB_ID:-$$}
HEAD_OUT_HOST=$repo/outputs/phone/runs/$RUN_TAG
HEAD_OUT=/phone/runs/$RUN_TAG
[[ ! -e $HEAD_OUT_HOST ]] || { echo "$HEAD_OUT_HOST exists; refusing to overwrite" >&2; exit 2; }
mkdir -p "$HEAD_OUT_HOST" "$repo/outputs/slurm"
cp "$MOTION_HOST" "$HEAD_OUT_HOST/motion.json"          # the trace this run replayed, next to its outputs
export GPU_NAME GPU_MEM_MIB GPU_CC GPU_TAG CONFIG RUN_TAG

SUMMARY=$repo/outputs/slurm/${SLURM_JOB_NAME:-job}-${SLURM_JOB_ID:-$$}.tsv
printf 'step\trc\tseconds\tstarted\n' >"$SUMMARY"
echo "== job ${SLURM_JOB_NAME:-?} ${SLURM_JOB_ID:-?} on $(hostname) at $(date -Is)"
echo "== GPU: $GPU_NAME, ${GPU_MEM_MIB} MiB, compute capability $GPU_CC (tag $GPU_TAG); CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "== configuration $CONFIG; this run's folder: $HEAD_OUT_HOST"
nvidia-smi
echo "== apptainer $(apptainer --version); TMP_DIR=$TMP_DIR; summary: $SUMMARY"

# step <name> <command...>: run, time and log one part of the job; never exits the job.
step() {
  local name=$1; shift
  local t0 rc
  t0=$(date +%s)
  echo
  echo "==== [$name] $(date -Is)"
  echo "     $*"
  "$@"
  rc=$?
  printf '%s\t%s\t%s\t%s\n' "$name" "$rc" "$(( $(date +%s) - t0 ))" "$(date -Is -d @"$t0")" >>"$SUMMARY"
  echo "==== [$name] rc=$rc after $(( $(date +%s) - t0 )) s"
  return $rc
}

# realtime <stream.json inside the containers>: the side-by-side real-time replay (CPU only).
realtime() {
  apptainer/run.sh worldmirror python - --stream "$1" < docker/phone/realtime_video.py
}

# stability <run dir inside the containers>: temporal warping error of <dir>/lossless.mkv
# (stability/warp_error.py, in worldmirror.sif) -> <dir>/stability/{per_pair.csv,summary.json}.
stability() {
  mkdir -p "$CACHE_DIR/torch"
  ( export APPTAINER_BIND="$CACHE_DIR/torch:/torch-home${APPTAINER_BIND:+,$APPTAINER_BIND}"
    apptainer/run.sh worldmirror python - --torch-home /torch-home --video "$1/lossless.mkv" \
      --poses "$1/lossless.json" --out "$1/stability" \
      --label "${SLURM_JOB_NAME:-job} $CONFIG ($GPU_NAME) job ${SLURM_JOB_ID:-?}" < stability/warp_error.py )
}

finish() {
  echo
  echo "== summary ($SUMMARY)"
  column -t -s $'\t' "$SUMMARY"
  # The job fails if any step failed, so sacct shows it.
  ! awk -F'\t' 'NR > 1 && $2 != 0 { bad = 1 } END { exit !bad }' "$SUMMARY"
}
