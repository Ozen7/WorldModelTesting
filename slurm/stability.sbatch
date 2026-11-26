#!/bin/bash
#SBATCH -J stability
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 01:00:00
#SBATCH -o outputs/slurm/%x-%j.out
# Temporal warping error (stability/warp_error.py, docs/plan.md) in worldmirror.sif, which has
# the pinned torch/torchvision and ffmpeg. The arguments go to the script; paths are the
# container's (/phone = outputs/phone). RAFT's weights (~20 MB) are kept in $CACHE_DIR/torch.
#   sbatch --nodelist=cheetah04 slurm/stability.sbatch --sanity --video /phone/<run>/generated.mp4 --out /phone/<run>/sanity
#   sbatch --nodelist=cheetah04 slurm/stability.sbatch --video /phone/<run>/frames.mkv --poses /phone/<run>/frames.json --out /phone/<run>/stability
. slurm/common.sh
mkdir -p "$CACHE_DIR/torch"
export APPTAINER_BIND="$CACHE_DIR/torch:/torch-home${APPTAINER_BIND:+,$APPTAINER_BIND}"
step warp-error apptainer/run.sh worldmirror python - --torch-home /torch-home "$@" < stability/warp_error.py
finish
