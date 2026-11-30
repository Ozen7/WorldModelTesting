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
# replay and the real-time video. moverse.sif's gsplat kernels are compiled for sm_80 only, so on
# the H100 (sm_90) and the RTX 5080 (sm_120) the run is expected to fail; it is attempted anyway
# and recorded as FAILED (docs/plan.md). Rebuilt 2026-11-16 with kernels for all four GPUs.
#   bash slurm/submit.sh moverse <RTX-5080|A100-40GB|A100-80GB|H100-NVL|all>
. slurm/common.sh
O=runs/$RUN_TAG
[[ $GPU_CC == 8.* ]] || echo "warning: moverse.sif's gsplat is built for sm_80; this GPU is compute capability $GPU_CC"
mkdir -p "outputs/moverse/$O"
S=apptainer/moverse/headless.py
run() { apptainer/run_moverse.sh python - "$@" < "$S"; }
bench_step poses     run poses --out "/outputs/$O/poses"
bench_step smoke     run smoke --steps 12 --out "/outputs/$O/smoke"
bench_step bench     run bench --steps 120 --out "/outputs/$O/bench"
bench_step bench-wan run bench --steps 120 --no-taehv --out "/outputs/$O/bench"
step head      run head --motion "$MOTION" --out "$HEAD_OUT/moverse" \
  && step realtime realtime "$HEAD_OUT/moverse/stream.json" \
  && step stability stability "$HEAD_OUT/moverse"
finish
