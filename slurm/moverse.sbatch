#!/bin/bash
#SBATCH -J moverse
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100_40gb
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 04:00:00
#SBATCH -o outputs/slurm/%x-%j.out
# MoVerse stage III (bundled alcove scene, as shipped): the pose-convention check, a short smoke
# session, two sustained benchmarks (TAEHV decoder and the full Wan VAE), then the live head-trace
# replay and the real-time video. A100 only for now: moverse.sif's gsplat kernels are compiled for
# sm_80, so an H100 needs the image rebuilt with TORCH_CUDA_ARCH_LIST="8.0;9.0".
#   sbatch slurm/moverse.sbatch
. slurm/common.sh
[[ $GPU_CC == 8.0 ]] || { echo "moverse.sif is built for sm_80 only; this GPU is compute capability $GPU_CC"; exit 3; }
mkdir -p outputs/moverse
S=apptainer/moverse/headless.py
run() { apptainer/run_moverse.sh python - "$@" < "$S"; }
step poses     run poses --out "/outputs/$GPU_TAG/poses"
step smoke     run smoke --steps 12 --out "/outputs/$GPU_TAG/smoke"
step bench     run bench --steps 120 --out "/outputs/$GPU_TAG/bench"
step bench-wan run bench --steps 120 --no-taehv --out "/outputs/$GPU_TAG/bench"
step head      run head --motion "$MOTION" --out "$HEAD_OUT/moverse" \
  && step realtime realtime "$HEAD_OUT/moverse/stream.json"
finish
