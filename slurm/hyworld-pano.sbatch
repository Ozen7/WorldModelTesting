#!/bin/bash
#SBATCH -J hyworld-pano
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100_40gb
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -t 03:00:00
#SBATCH -o outputs/slurm/%x-%j.out
# HY-World 2.0's panorama with the Qwen-Image-Edit backend (upstream's defaults: 960x1952, 40
# steps, true CFG 7.5) from the Messy_Room photo, timed; then a 90-degree view of it steered by
# the head trace (rotation only) and the real-time replay. The 20B model needs ~54 GiB, so on a
# GPU under 80 GB the weights are offloaded group by group (OFFLOAD=group); on the H100 NVL they
# stay on the GPU (OFFLOAD=none). Override with OFFLOAD=none|model|group|sequential.
#   sbatch slurm/hyworld-pano.sbatch                            # A100 40 GB
#   sbatch --constraint=h100_94gb slurm/hyworld-pano.sbatch     # H100 NVL 94 GB
. slurm/common.sh
in=outputs/hyworld/messy_room/input.png
[[ -f $in ]] || { mkdir -p "$(dirname "$in")"; cp HY-World-2.0/examples/worldrecon/realistic/Messy_Room/frame_0000.png "$in"; }
offload=${OFFLOAD:-auto}
[[ $offload != auto ]] || { (( GPU_MEM_MIB > 80000 )) && offload=none || offload=group; }
out=$HEAD_OUT/hyworld-qwen
mkdir -p "$HEAD_OUT_HOST/hyworld-qwen"
step panorama apptainer/run_hyworld.sh hyworld-pano python /work/pano_qwen.py \
    --image /data/messy_room/input.png --save "$out/panorama.png" --json "$out/panorama_timing.json" --offload "$offload" \
  && step look-around apptainer/run.sh worldmirror python - --pano "$out/panorama.png" \
    --pano-timing "$out/panorama_timing.json" --motion "$MOTION" --out "$out" < apptainer/hyworld/pano_look_around.py \
  && step realtime realtime "$out/stream.json"
finish
