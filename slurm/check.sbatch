#!/bin/bash
#SBATCH -J wm-check
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 00:45:00
#SBATCH -o outputs/slurm/%x-%j.out
# Quick check of every image on one GPU, no model weights loaded (a few minutes). Run it once
# per GPU configuration before the long jobs; it catches a driver that is too old for an image,
# kernels not built for the GPU (torch builds, gsplat in moverse.sif and worldmirror.sif) and
# missing EGL. Pin it to the configuration's node (docs/plan.md):
#   sbatch --nodelist=nekomata01 slurm/check.sbatch     # RTX-5080
#   sbatch --nodelist=serval08 slurm/check.sbatch       # H100-NVL
. slurm/common.sh
mkdir -p outputs/matrix-game-4
step mg4-torch    apptainer/matrix-game-4/run.sh python /scripts/gpu_check.py
step mg4-egl-game apptainer/matrix-game-4/run.sh python /scripts/session.py --resources /weights/Matrix-Game-4.0 \
                    --reference-only --preroll 1 --seconds 3 --out "/outputs/check-$GPU_TAG"
step panoworld    apptainer/panoworld/run.sh python - < apptainer/panoworld/check_gpu.py
step moverse      apptainer/moverse/run.sh python - --gsplat < slurm/gpu_check.py
step hyworld-pano apptainer/hyworld/run.sh hyworld-pano python - < slurm/gpu_check.py
step worldmirror  apptainer/run.sh worldmirror python - --gsplat < slurm/gpu_check.py
step matrix-game-2 apptainer/run.sh matrix-game-2 python - < slurm/gpu_check.py
finish
