#!/bin/bash
#SBATCH -J matrix-game-4
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 03:00:00
#SBATCH -o outputs/slurm/%x-%j.out
# Matrix-Game 4.0 (Ancient Egypt, --preset realtime, fixed prompt), headless: the native game
# renders over EGL and the model re-renders each block. Torch/driver check, camera sign check,
# a 60 s benchmark at upstream's 40 fps capture, then the head trace driving the game camera and
# the real-time replay, then the stability metric on the head run's lossless frames. Upstream
# measured ~38-39 fps on an A100-SXM4-80GB. PRESET=rtx5080 selects upstream's 16 GB preset (FP8
# linear layers: half size), only for a GPU where the released preset is INFEASIBLE (docs/plan.md).
#   bash slurm/submit.sh matrix-game-4 <RTX-5080|A100-40GB|A100-80GB|H100-NVL|all>
. slurm/common.sh
O=runs/$RUN_TAG
mkdir -p "outputs/matrix-game-4/$O"
preset=${PRESET:-realtime}
R=(--resources /weights/Matrix-Game-4.0 --preset "$preset" --prompt-mode fixed)
mg4() { apptainer/matrix-game-4/run.sh "$@"; }
bench_step gpu-check  mg4 python /scripts/gpu_check.py
bench_step signs      mg4 python /scripts/session.py "${R[@]}" --script signs --seconds 6 --out "/outputs/$O/signs" \
  && bench_step signs-check mg4 python /scripts/check_signs.py "/outputs/$O/signs"
bench_step bench      mg4 python /scripts/session.py "${R[@]}" --fps 40 --seconds 60 --out "/outputs/$O/bench-fps40"
step head       mg4 python /scripts/session.py "${R[@]}" --fps 40 --motion "$MOTION" --lossless \
                  --label "$GPU_NAME, 864x480, preset $preset" --out "$HEAD_OUT/matrix-game-4" \
  && step realtime realtime "$HEAD_OUT/matrix-game-4/stream.json" \
  && step stability stability "$HEAD_OUT/matrix-game-4"
finish
