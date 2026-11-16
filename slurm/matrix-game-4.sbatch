#!/bin/bash
#SBATCH -J matrix-game-4
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100_40gb
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 03:00:00
#SBATCH -o outputs/slurm/%x-%j.out
# Matrix-Game 4.0 (Ancient Egypt, --preset realtime, fixed prompt), headless: the native game
# renders over EGL and the model re-renders each block. Torch/driver check, camera sign check,
# a 60 s benchmark at upstream's 40 fps capture, then the head trace driving the game camera and
# the real-time replay. Upstream measured ~38-39 fps on an A100-SXM4-80GB.
#   sbatch slurm/matrix-game-4.sbatch                           # A100 40 GB
#   sbatch --constraint=h100_94gb slurm/matrix-game-4.sbatch    # H100 NVL 94 GB
. slurm/common.sh
mkdir -p outputs/matrix-game-4
R=(--resources /weights/Matrix-Game-4.0 --preset realtime --prompt-mode fixed)
mg4() { apptainer/run_matrix_game_4.sh "$@"; }
step gpu-check  mg4 python /scripts/gpu_check.py
step signs      mg4 python /scripts/session.py "${R[@]}" --script signs --seconds 6 --out "/outputs/$GPU_TAG/signs" \
  && step signs-check mg4 python /scripts/check_signs.py "/outputs/$GPU_TAG/signs"
step bench      mg4 python /scripts/session.py "${R[@]}" --fps 40 --seconds 60 --out "/outputs/$GPU_TAG/bench-fps40"
step head       mg4 python /scripts/session.py "${R[@]}" --fps 40 --motion "$MOTION" \
                  --label "$GPU_NAME, 864x480, preset realtime" --out "$HEAD_OUT/matrix-game-4" \
  && step realtime realtime "$HEAD_OUT/matrix-game-4/stream.json"
finish
