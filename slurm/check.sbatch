#!/bin/bash
#SBATCH -J wm-check
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100_40gb
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 00:45:00
#SBATCH -o outputs/slurm/%x-%j.out
# Quick check of every image on one GPU type, no model weights loaded (a few minutes). Run it
# once per GPU type before the long jobs; it catches a driver that is too old for an image,
# kernels not built for the GPU (gsplat in moverse.sif is sm_80 only) and missing EGL.
#   sbatch slurm/check.sbatch                           # A100 40 GB (cheetah01)
#   sbatch --constraint=h100_94gb slurm/check.sbatch    # H100 NVL 94 GB (serval03, serval06-09)
. slurm/common.sh
mkdir -p outputs/matrix-game-4
step mg4-torch    apptainer/run_matrix_game_4.sh python /scripts/gpu_check.py
step mg4-egl-game apptainer/run_matrix_game_4.sh python /scripts/session.py --resources /weights/Matrix-Game-4.0 \
                    --reference-only --preroll 1 --seconds 3 --out "/outputs/check-$GPU_TAG"
step panoworld    apptainer/run_panoworld.sh python - < apptainer/panoworld/check_gpu.py
step moverse      apptainer/run_moverse.sh python - --gsplat < slurm/gpu_check.py
step hyworld-pano apptainer/run_hyworld.sh hyworld-pano python - < slurm/gpu_check.py
step worldmirror  apptainer/run.sh worldmirror python - < slurm/gpu_check.py
finish
