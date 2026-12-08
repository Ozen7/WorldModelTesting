#!/bin/bash
#SBATCH -J moverse
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 04:00:00
#SBATCH -o outputs/slurm/%x-%j.out
# MoVerse stage III (bundled alcove scene, as shipped): the pose-convention check, a short smoke
# session, two sustained benchmarks (TAEHV decoder and the full Wan VAE), then the live head-trace
# replay, the real-time video and the stability metric. moverse.sif's gsplat kernels are built for
# all four configurations' GPUs (sm_80, 8.9, 9.0, 12.0; rebuilt 2026-11-16).
#   bash slurm/submit.sh moverse <RTX-5080|A100-40GB|A100-80GB|H100-NVL|all>
. slurm/common.sh
O=runs/$RUN_TAG
mkdir -p "outputs/moverse/$O"
S=apptainer/moverse/headless.py
run() { apptainer/moverse/run.sh python - "$@" < "$S"; }
bench_step poses     run poses --out "/outputs/$O/poses"
bench_step smoke     run smoke --steps 12 --out "/outputs/$O/smoke"
bench_step bench     run bench --steps 120 --out "/outputs/$O/bench"
bench_step bench-wan run bench --steps 120 --no-taehv --out "/outputs/$O/bench"
step head      run head --motion "$MOTION" --out "$HEAD_OUT/moverse" \
  && step realtime realtime "$HEAD_OUT/moverse/stream.json" \
  && step stability stability "$HEAD_OUT/moverse"
finish
