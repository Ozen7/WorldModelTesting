#!/bin/bash
#SBATCH -J matrix-game-2
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -o outputs/slurm/%x-%j.out
# Matrix-Game 2.0 (universal distilled model, upstream's default session of 360 output frames, no
# offloading): a 30-step benchmark on the fixed action script, then the head trace (the calibrated
# mapping of $TRACE, docs/motion-input.md; with a walk also W/S/A/D) replayed live on the real clock
# after a warm-up session (benchmark.py --live, since 2026-11-29; earlier runs reconstructed it) with every frame kept losslessly, the real-time replay
# and the stability metric. The first run on a GPU type compiles the model (~9-15 min, cached in
# $CACHE_DIR/matrix-game-2).
#   bash slurm/submit.sh matrix-game-2 <RTX-5080|A100-40GB|A100-80GB|H100-NVL|all>
. slurm/common.sh
O=runs/$RUN_TAG
mkdir -p "outputs/matrix-game-2/$O"
out=$HEAD_OUT/matrix-game-2
mkdir -p "$HEAD_OUT_HOST/matrix-game-2"
cp "$TRACE_HOST/matrix-game/actions.json" "$HEAD_OUT_HOST/matrix-game-2/"
# OFFLOAD=1 (user's exception, 2026-12-04; submit with -J matrix-game-2-offload): the VAE encoder and CLIP
# move to the CPU after encoding the start image (benchmark.py --offload-encoders: the one line
# self.vae.to("cpu") after upstream's inference_streaming.py:115). Not the released configuration:
# Matrix-Game 2.0 on the RTX 5080 stays INFEASIBLE; this run is a labeled datapoint only.
extra=(); [[ ${OFFLOAD:-0} == 1 ]] && extra=(--offload-encoders)
mg2() { apptainer/run.sh matrix-game-2 python - "$@" "${extra[@]}" < docker/matrix-game-2/benchmark.py; }
bench_step bench mg2 --steps 30 --max-frames 360 --out "/outputs/$O/bench"
step head  mg2 --actions "$out/actions.json" --max-frames 360 --lossless --live --out "$out" \
  && step stream apptainer/run.sh worldmirror python - mg2 "$out" < docker/phone/make_stream.py \
  && step realtime realtime "$out/stream.json" \
  && step stability stability "$out"
finish
