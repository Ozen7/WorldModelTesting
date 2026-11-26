#!/bin/bash
#SBATCH -J matrix-game-2
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -o outputs/slurm/%x-%j.out
# Matrix-Game 2.0 (universal distilled model, upstream's default session of 360 output frames, no
# offloading): a 30-step benchmark on the fixed action script, then the head trace (10 steps of the
# calibrated mapping, docs/motion-input.md) with every frame kept losslessly, the real-time replay
# and the stability metric. The first run on a GPU type compiles the model (~9-15 min, cached in
# $CACHE_DIR/matrix-game-2).
#   bash slurm/submit.sh matrix-game-2 <RTX-5080|A100-40GB|A100-80GB|H100-NVL|all>
. slurm/common.sh
O=runs/$RUN_TAG
mkdir -p "outputs/matrix-game-2/$O"
out=$HEAD_OUT/matrix-game-2
mkdir -p "$HEAD_OUT_HOST/matrix-game-2"
cp outputs/phone/a100/alyx-p43-0500/matrix-game/actions.json "$HEAD_OUT_HOST/matrix-game-2/"
mg2() { apptainer/run.sh matrix-game-2 python - "$@" < docker/matrix-game-2/benchmark.py; }
step bench mg2 --steps 30 --max-frames 360 --out "/outputs/$O/bench"
step head  mg2 --actions "$out/actions.json" --max-frames 360 --lossless --out "$out" \
  && step stream apptainer/run.sh worldmirror python - mg2 "$out" < docker/phone/make_stream.py \
  && step realtime realtime "$out/stream.json" \
  && step stability stability "$out"
finish
