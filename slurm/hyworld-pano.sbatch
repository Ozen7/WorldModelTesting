#!/bin/bash
#SBATCH -J hyworld-pano
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 03:00:00
#SBATCH -o outputs/slurm/%x-%j.out
# HY-World 2.0's panorama with the Qwen-Image-Edit backend (upstream's defaults: 960x1952, 40
# steps, true CFG 7.5) from the Messy_Room photo, timed; then a 90-degree view of it steered by
# the head trace (rotation only) and the real-time replay. Weights stay on the GPU on every
# configuration (no offloading, docs/plan.md): the ~54 GiB model is INFEASIBLE below that.
# Then the stability metric on the views' lossless frames.
#   bash slurm/submit.sh hyworld-pano <RTX-5080|A100-40GB|A100-80GB|H100-NVL|all>
. slurm/common.sh
in=outputs/hyworld/messy_room/input.png
[[ -f $in ]] || { mkdir -p "$(dirname "$in")"; cp HY-World-2.0/examples/worldrecon/realistic/Messy_Room/frame_0000.png "$in"; }
out=$HEAD_OUT/hyworld-qwen
mkdir -p "$HEAD_OUT_HOST/hyworld-qwen"
step panorama apptainer/hyworld/run.sh hyworld-pano python /work/pano_qwen.py \
    --image /data/messy_room/input.png --save "$out/panorama.png" --json "$out/panorama_timing.json" --offload none \
  && step look-around apptainer/run.sh worldmirror python - --pano "$out/panorama.png" \
    --pano-timing "$out/panorama_timing.json" --motion "$MOTION" --out "$out" < apptainer/hyworld/pano_look_around.py \
  && step realtime realtime "$out/stream.json" \
  && step stability stability "$out"
finish
